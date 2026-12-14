"""Self-play Double DQN for Connect 4, with optional heuristic reward shaping.

Both sides share one Q-network. Every state is seen from the side to move, so
the bootstrap target negates the opponent's value (negamax form):

    y = r + F + gamma * (1 - done) * (-Q_target(s', argmax_a' Q_online(s', a')))

r = 1 when the move wins, else 0. F is the shaping term:
  off        F = 0
  potential  F = lam * (gamma * Phi(s') - Phi(s))   (Ng et al., 1999)
  naive      F = lam * Phi(s')
Phi is tanh(h / 30) of the Sheoran et al. (2022) window score h, taken from the
mover's side; Phi(s') = 0 at terminal states. Because h is antisymmetric
between the two players, the potential form leaves the optimal policy unchanged.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from c4 import COLS, Boards, heuristic, heuristic_move


class QNet(nn.Module):
    def __init__(self, ch=64, hidden=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 42, hidden), nn.ReLU(), nn.Linear(hidden, COLS))

    def forward(self, x):
        return self.head(self.conv(x))


def masked_argmax(q, legal):
    return q.masked_fill(~legal, -1e9).argmax(1)


def phi(state):
    return torch.tanh(heuristic(state) / 30.0)


@torch.no_grad()
def win_rate_vs_random(net, n, device):
    """Greedy net vs uniform random, n games as first and n as second player."""
    out = {}
    for net_first in (True, False):
        b = Boards(n, device)
        result = torch.zeros(n, device=device)  # +1 net win, -1 net loss, 0 draw
        alive = torch.ones(n, dtype=torch.bool, device=device)
        net_to_move = net_first
        while alive.any():
            b.reset(~alive)  # finished games keep running from scratch; result is frozen
            legal = b.legal()
            if net_to_move:
                a = masked_argmax(net(b.state), legal)
            else:
                a = torch.multinomial(legal.float(), 1).squeeze(1)
            win, draw = b.step(a)
            result[alive & win] = 1.0 if net_to_move else -1.0
            alive &= ~(win | draw)
            net_to_move = not net_to_move
        out["first" if net_first else "second"] = (result > 0).float().mean().item()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--shaping", choices=["off", "potential", "naive"], default="off")
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--opponent", choices=["self", "heuristic", "mixed"], default="self",
                   help="who plays the other side during data collection")
    p.add_argument("--steps", type=int, default=20000, help="vectorised env steps")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--updates_per_step", type=int, default=1)
    p.add_argument("--buffer", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target_every", type=int, default=1000)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--eps_frac", type=float, default=0.3)
    p.add_argument("--warmup", type=int, default=100, help="env steps before updates")
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.shaping == "off":
        args.lam = 0.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    net, tgt = QNet().to(dev), QNet().to(dev)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    cap = args.buffer
    S = torch.zeros(cap, 2, 6, 7, dtype=torch.uint8, device=dev)
    S2 = torch.zeros_like(S)
    A = torch.zeros(cap, dtype=torch.long, device=dev)
    R = torch.zeros(cap, device=dev)
    D = torch.zeros(cap, dtype=torch.bool, device=dev)
    L2 = torch.zeros(cap, COLS, dtype=torch.bool, device=dev)
    ptr, size = 0, 0

    b = Boards(args.envs, dev)
    # Fixed-opponent games: the heuristic agent plays one side, the learner the
    # other. All moves go to the replay buffer; only the data changes.
    learner_side = torch.randint(0, 2, (args.envs,), device=dev)
    use_fixed = torch.full((args.envs,), args.opponent == "heuristic", device=dev)
    if args.opponent == "mixed":
        use_fixed = torch.rand(args.envs, device=dev) < 0.5
    log = open(out / "log.jsonl", "w")
    t0, updates = time.time(), 0
    games = torch.zeros((), device=dev)
    plies_done = torch.zeros((), device=dev)
    for step in range(1, args.steps + 1):
        eps = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end) * step / (args.eps_frac * args.steps))
        s = b.state.clone()
        legal = b.legal()
        with torch.no_grad():
            greedy = masked_argmax(net(s), legal)
        rand = torch.multinomial(legal.float(), 1).squeeze(1)
        a = torch.where(torch.rand(args.envs, device=dev) < eps, rand, greedy)
        if args.opponent != "self":
            fixed = use_fixed & (b.ply % 2 != learner_side)
            a = torch.where(fixed, heuristic_move(s, b.height, legal), a)
        win, draw = b.step(a)
        done = win | draw
        s2 = b.state.clone()
        r = win.float()
        if args.shaping != "off":
            phi_next = torch.where(done, 0.0, -phi(s2))  # mover's side of s'
            if args.shaping == "potential":
                r = r + args.lam * (args.gamma * phi_next - phi(s))
            else:
                r = r + args.lam * phi_next
        idx = (torch.arange(args.envs, device=dev) + ptr) % cap
        S[idx], S2[idx], A[idx], R[idx], D[idx] = s.to(torch.uint8), s2.to(torch.uint8), a, r, done
        L2[idx] = b.legal()
        ptr, size = (ptr + args.envs) % cap, min(size + args.envs, cap)
        games += done.sum()
        plies_done += b.ply[done].sum()
        b.reset(done)
        if args.opponent != "self":
            learner_side = torch.where(done, torch.randint(0, 2, (args.envs,), device=dev), learner_side)
            if args.opponent == "mixed":
                use_fixed = torch.where(done, torch.rand(args.envs, device=dev) < 0.5, use_fixed)

        if step >= args.warmup:
            for _ in range(args.updates_per_step):
                j = torch.randint(0, size, (args.batch,), device=dev)
                s_b, s2_b = S[j].float(), S2[j].float()
                q = net(s_b).gather(1, A[j][:, None]).squeeze(1)
                with torch.no_grad():
                    a2 = masked_argmax(net(s2_b), L2[j])
                    v2 = tgt(s2_b).gather(1, a2[:, None]).squeeze(1)
                    y = R[j] + args.gamma * (~D[j]).float() * (-v2)
                loss = F.smooth_l1_loss(q, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                updates += 1
                if updates % args.target_every == 0:
                    tgt.load_state_dict(net.state_dict())

        if step % args.log_every == 0:
            wr = win_rate_vs_random(net, 500, dev)
            rec = {"step": step, "env_plies": step * args.envs, "updates": updates, "eps": round(eps, 4),
                   "loss": loss.item() if step >= args.warmup else None,
                   "vs_random_first": wr["first"], "vs_random_second": wr["second"],
                   "mean_game_len": round((plies_done / games.clamp(min=1)).item(), 2), "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            games.zero_()
            plies_done.zero_()
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(net.state_dict(), out / f"ckpt_{step:07d}.pt")


if __name__ == "__main__":
    main()
