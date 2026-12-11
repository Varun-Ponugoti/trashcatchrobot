import os
from collections import defaultdict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

                                                                       
BLUE, LIGHT, ORANGE, GREEN, GREY = "#1D4E89", "#9DB3CC", "#C0601A", "#3E8E5B", "#555555"
PALETTE = [BLUE, ORANGE, GREEN, "#7A4E9C", LIGHT, GREY]
COL_W = 3.3                                  
FULL_W = 7.0                     


# Configure plot styling and fonts.
def setup_style(font_size=8):
    fams = {f.name for f in font_manager.fontManager.ttflist}
    serif = [f for f in ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman", "STIXGeneral",
                         "Liberation Serif", "DejaVu Serif"] if f in fams]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": serif, "mathtext.fontset": "stix",
        "font.size": font_size, "axes.labelsize": font_size, "axes.titlesize": font_size + 0.5,
        "legend.fontsize": font_size - 1, "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,
    })


# Save a figure when requested and return it.
def _finish(fig, save_as):
    if save_as:
        d = os.path.dirname(save_as)
        if d:
            os.makedirs(d, exist_ok=True)
        fig.savefig(save_as, bbox_inches="tight", pad_inches=0.01)
    return fig


# Return a list of plot colors.
def _colors(n):
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


                                                                          
class TorchRecurrentPolicy:

    # Initialize the policy wrapper.
    def __init__(self, model, deterministic=True, forward=None, device="cpu"):
        import torch
        self.torch = torch
        self.model = model.to(device).eval()
        self.deterministic = deterministic
        self.forward = forward
        self.device = device

    # Reset the policy state for a new episode.
    def reset(self):
        return None                                                      

    # Choose an action from the current observation.
    def __call__(self, obs, hidden):
        torch = self.torch
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).view(1, 1, -1)
            if self.forward is not None:
                mean, hidden = self.forward(self.model, x, hidden)
                log_std = None
            else:
                out = self.model(x, hidden)
                mean, hidden = out[0], out[-1]
                log_std = out[1] if len(out) >= 3 else None
            mean = mean.reshape(-1)
            if self.deterministic or log_std is None:
                a = mean
            else:
                a = mean + torch.exp(log_std.reshape(-1)) * torch.randn_like(mean)
        return np.clip(a.cpu().numpy(), -1.0, 1.0), hidden


class FunctionPolicy:

    # Initialize the policy wrapper.
    def __init__(self, fn, env=None):
        self.fn, self.env = fn, env

    # Reset the policy state for a new episode.
    def reset(self):
        return None

    # Choose an action from the current observation.
    def __call__(self, obs, state):
        a = self.fn(obs, self.env) if self.env is not None else self.fn(obs)
        return np.clip(np.asarray(a, dtype=np.float32).reshape(1), -1, 1), state


# Create a policy that selects random actions.
def random_policy():
    return FunctionPolicy(lambda obs: np.random.uniform(-1, 1))


# Convert the supplied object into a supported policy.
def _as_policy(p):
    if hasattr(p, "reset") and callable(p):
        return p
    if hasattr(p, "parameters"):                          
        return TorchRecurrentPolicy(p)
    if callable(p):
        return FunctionPolicy(p)
    raise TypeError("policy must be a torch model, a policy object, or a function obs -> action")


                                                                                  
# Run policy episodes and collect evaluation data.
def run_episodes(env, policy, n_episodes=100, seed=10_000, record=False, max_record=5):
    policy = _as_policy(policy)
    u = env.unwrapped
    throws, episodes, traces = [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        state = policy.reset()
        ep_ret, steps, info = 0.0, 0, {}
        battery_start = getattr(u, "battery_start", None)
        trace = defaultdict(list) if (record and ep < max_record) else None

        while True:
            action, state = policy(obs, state)
            if trace is not None:
                _record_step(trace, u, obs, action)
            obs, r, term, trunc, info = env.step(action)
            ep_ret += float(r)
            steps += 1
            landed = info.get("landed", info.get("caught", False) or info.get("missed", False))
            if landed:
                throws.append({
                    "episode": ep,
                    "caught": bool(info.get("caught", False)),
                    "sorted": (bool(info["correct_bin"]) if "correct_bin" in info else None),                       
                    "missed": bool(info.get("missed", False)),
                    "kind": info.get("kind"),
                    "recyclable": info.get("recyclable"),
                    "throw_speed": info.get("throw_speed"),
                    "hidden": info.get("throw_was_hidden"),
                    "throw_side": info.get("throw_side"),
                    "battery_start": battery_start,
                    "battery": info.get("battery"),
                    "step": steps,
                })
                if trace is not None:
                    trace["landings"].append((steps, bool(info.get("caught", False))))
            if term or trunc:
                break

        stats = info.get("episode", {})
        episodes.append({
            "episode": ep, "return": ep_ret, "length": steps,
            "success": info.get("success"),                                      
            "distance": info.get("distance"),                   
            "battery_start": battery_start,
            "battery_end": info.get("battery"),
            "battery_empty": bool(info.get("battery_empty", False)),
            "throws": info.get("throws_done"),
            "sorted": stats.get("sorted"), "caught": stats.get("caught"),
        })
        if trace is not None:
            traces.append({k: np.asarray(v) if k != "landings" else v for k, v in trace.items()})

    return {"throws": throws, "episodes": episodes, "traces": traces}


# Record one environment step for plotting.
def _record_step(trace, u, obs, action):
    trace["obs"].append(np.asarray(obs, dtype=np.float32))
    trace["action"].append(float(np.asarray(action).reshape(-1)[0]))
    robot = getattr(u, "robot", None)
    trace["robot_x"].append(robot.center if robot is not None else np.nan)
    trash = getattr(u, "trash", None)
    active = getattr(u, "trash_active", trash is not None)
    trace["obj_x"].append(trash.x if (trash is not None and active) else np.nan)
    trace["obj_y"].append(trash.y if (trash is not None and active) else np.nan)
    target = getattr(u, "target", None)                                  
    trace["target_x"].append(target.x if target is not None else np.nan)
    trace["battery"].append(getattr(u, "battery", np.nan) if hasattr(u, "battery_start") else np.nan)
    hidden = u.object_hidden() if hasattr(u, "object_hidden") and active else False
    trace["hidden"].append(bool(hidden))


# Evaluate multiple policies using the same seeds.
def compare_models(make_env, policies, n_episodes=100, seed=10_000, **kw):
    out = {}
    for name, p in policies.items():
        env = make_env()
        out[name] = run_episodes(env, p, n_episodes=n_episodes, seed=seed, **kw)
        env.close()
    return out


# Evaluate a policy across starting battery ranges.
def battery_sweep(make_env, policy, ranges, n_episodes=50, seed=10_000):
    out = {}
    for lo, hi in ranges:
        env = make_env()
        env.unwrapped.battery_start_range = (lo, hi)
        out[f"{lo:g}–{hi:g}"] = run_episodes(env, policy, n_episodes=n_episodes, seed=seed)
        env.close()
    return out


                                                                         
# Calculate the percentage of rows matching a metric.
def rate(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return 100.0 * np.mean(vals) if vals else np.nan


# Calculate the overall success rate for evaluation results.
def success_rate(res, metric="auto"):
    if metric == "auto":
        if res["throws"]:
            metric = "sorted" if any(t["sorted"] is not None for t in res["throws"]) else "caught"
        else:
            metric = "success"
    rows = res["episodes"] if metric == "success" else res["throws"]
    return rate(rows, metric)


# Print a summary of evaluation results.
def print_summary(results):
    if "throws" in results:
        results = {"model": results}
    print(f"{'model':<22}{'throws':>8}{'caught %':>10}{'sorted %':>10}{'success %':>11}{'return':>9}")
    for name, res in results.items():
        t, e = res["throws"], res["episodes"]
        print(f"{name:<22}{len(t):>8}{rate(t, 'caught'):>10.1f}{rate(t, 'sorted'):>10.1f}"
              f"{rate(e, 'success'):>11.1f}{np.mean([x['return'] for x in e]):>9.2f}")


                                                                       
# Normalize one result or multiple results into a dictionary.
def _single(results):
    return {"model": results} if "throws" in results else results


# Plot training or evaluation learning curves.
def plot_learning_curves(curves, xlabel="training steps (thousands)", ylabel="eval success",
                         steps_per_point=None, smooth=1, ref=None, ylim=None,
                         figsize=(COL_W, 1.8), save_as=None):
    fig, ax = plt.subplots(figsize=figsize)
    for (label, data), c in zip(curves.items(), _colors(len(curves))):
        if isinstance(data, tuple):
            x, y = np.asarray(data[0], float), np.asarray(data[1], float)
        else:
            y = np.asarray(data, float)
            x = np.arange(1, len(y) + 1) * (steps_per_point / 1e3 if steps_per_point else 1)
        if smooth > 1 and len(y) >= smooth:
            y = np.convolve(y, np.ones(smooth) / smooth, mode="valid")
            x = x[smooth - 1:]
        ax.plot(x, y, color=c, lw=1.2, label=label)
    for (label, y), c in zip((ref or {}).items(), _colors(len(ref or {}))):
        ax.axhline(y, color=c, lw=0.8, ls="--", label=label)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False)
    return _finish(fig, save_as), ax


# Plot a summary of results across stages.
def plot_stage_summary(values, reference=None, highlight=None, ylabel="test success (%)",
                       figsize=(COL_W, 1.95), save_as=None):
    names = list(values)
    x = np.arange(len(names))
    cols = [(highlight or {}).get(n, BLUE) for n in names]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, [values[n] for n in names], 0.62, color=cols, zorder=2)
    if reference:
        idx = [i for i, n in enumerate(names) if n in reference]
        ax.plot(idx, [reference[names[i]] for i in idx], color="black", lw=1.1, ls=(0, (3, 2)),
                marker="o", ms=2.5, zorder=3, label="rule-based reference")
        ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.12))
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 110); ax.set_ylabel(ylabel)
    return _finish(fig, save_as), ax


# Plot the proportions of sorted, caught, and missed throws.
def plot_outcomes(results, figsize=(COL_W, 1.7), save_as=None):
    results = _single(results)
    names = list(results)
    x = np.arange(len(names))
    srt = np.array([rate(results[n]["throws"], "sorted") for n in names])
    cau = np.array([rate(results[n]["throws"], "caught") for n in names])
    mis = np.array([rate(results[n]["throws"], "missed") for n in names])
    wrong = np.nan_to_num(cau - srt)
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, srt, 0.55, color=BLUE, label="sorted")
    ax.bar(x, wrong, 0.55, bottom=srt, color=LIGHT, label="caught, wrong half")
    ax.bar(x, mis, 0.55, bottom=srt + wrong, color=ORANGE, label="missed")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 100); ax.set_ylabel("throws (%)")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.15))
    return _finish(fig, save_as), ax


# Plot success rates grouped by a throw property.
def plot_success_by(results, by="kind", metric="sorted", reference=None, order=None,
                    labels=None, ylabel=None, figsize=(COL_W, 1.7), save_as=None):
    results = _single(results)
    if isinstance(reference, str):
        ref_res = results[reference]
        results = {k: v for k, v in results.items() if k != reference}
        reference = _group_rates(ref_res["throws"], by, metric)
    groups = order or sorted({t[by] for r in results.values() for t in r["throws"]
                              if t.get(by) is not None}, key=str)
    if not groups:
        raise ValueError(f"No throws have '{by}' recorded in this stage's environment.")
    if by == "hidden" and labels is None:
        labels = {True: "hidden", False: "visible"}
    n = len(results)
    width = 0.8 / n
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=figsize)
    for i, ((name, res), c) in enumerate(zip(results.items(), _colors(n))):
        g = _group_rates(res["throws"], by, metric)
        ax.bar(x - 0.4 + width * (i + 0.5), [g.get(k, np.nan) for k in groups], width * 0.95,
               color=c, label=name)
    if reference:
        for i, k in enumerate(groups):
            if k in reference:
                ax.plot([x[i] - 0.42, x[i] + 0.42], [reference[k]] * 2, color="black", lw=1, ls=(0, (3, 2)))
        ax.plot([], [], color="black", lw=1, ls=(0, (3, 2)), label="reference")
    ax.set_xticks(x)
    ax.set_xticklabels([(labels or {}).get(k, str(k).replace("_", " ")) for k in groups])
    ax.set_ylim(0, 115); ax.set_ylabel(ylabel or f"{metric} (%)")
    ax.legend(loc="upper center", ncol=min(n + bool(reference), 3), frameon=False,
              bbox_to_anchor=(0.5, 1.12))
    return _finish(fig, save_as), ax


# Calculate a metric rate for each group.
def _group_rates(throws, by, metric):
    groups = defaultdict(list)
    for t in throws:
        if t.get(by) is not None:
            groups[t[by]].append(t)
    return {k: rate(v, metric) for k, v in groups.items()}


# Plot success rate against throw speed.
def plot_success_vs_speed(results, metric="sorted", n_bins=6, figsize=(COL_W, 1.6), save_as=None):
    results = _single(results)
    speeds = [t["throw_speed"] for r in results.values() for t in r["throws"] if t["throw_speed"] is not None]
    if not speeds:
        raise ValueError("No throw speeds recorded (Stage 1 has no throws).")
    edges = np.linspace(min(speeds), max(speeds), n_bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=figsize)
    for (name, res), c in zip(results.items(), _colors(len(results))):
        ys = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            rows = [t for t in res["throws"] if t["throw_speed"] is not None and lo <= t["throw_speed"] <= hi]
            ys.append(rate(rows, metric))
        ax.plot(mids, ys, color=c, marker="o", ms=3, lw=1.2, label=name)
    ax.set_xlabel("throw speed"); ax.set_ylabel(f"{metric} (%)"); ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    return _finish(fig, save_as), ax


# Plot success and battery depletion across battery ranges.
def plot_battery_sweep(sweep, metric="sorted", figsize=(COL_W, 1.5), save_as=None):
    names = list(sweep)
    x = np.arange(len(names))
    succ = [rate(sweep[n]["throws"], metric) for n in names]
    empty = [rate(sweep[n]["episodes"], "battery_empty") for n in names]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, succ, 0.55, color=BLUE, label=f"{metric} (%)")
    ax.plot(x, empty, color=ORANGE, marker="o", ms=3, lw=1.1, label="battery ran out (% episodes)")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_xlabel("starting battery level"); ax.set_ylim(0, 110)
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.12))
    return _finish(fig, save_as), ax


# Plot the step-by-step behavior of one episode.
def plot_episode(env, policy, seed=10_000, max_steps=None, figsize=(COL_W, 2.6), save_as=None):
    res = run_episodes(env, policy, n_episodes=1, seed=seed, record=True, max_record=1)
    tr = res["traces"][0]
    t = np.arange(len(tr["action"]))
    if max_steps:
        t = t[:max_steps]
    has_batt = not np.all(np.isnan(tr["battery"]))
    n = 3 if has_batt else 2
    fig, axs = plt.subplots(n, 1, figsize=figsize, sharex=True,
                            gridspec_kw={"height_ratios": [2.2, 1] + ([1] if has_batt else [])})
    ax = axs[0]
    ax.plot(t, tr["robot_x"][t], color=BLUE, lw=1.2, label="robot")
    ox = tr["obj_x"][t].astype(float)
    hid = tr["hidden"][t]
    if not np.all(np.isnan(ox)):
        ax.plot(t, np.where(hid, np.nan, ox), color=ORANGE, lw=1.0, label="object x")
    if hid.any():
        ax.plot(t, np.where(hid, ox, np.nan), color=GREY, lw=1.0, ls=":", label="object hidden")
    if not np.all(np.isnan(tr["target_x"])):
        ax.plot(t, tr["target_x"][t], color=GREEN, lw=1.0, ls="--", label="flag")
    for s, caught in tr.get("landings", []):
        if s - 1 < len(t):
            ax.plot(s - 1, tr["robot_x"][s - 1], "o" if caught else "x", ms=4,
                    color=GREEN if caught else "#B33A2E", zorder=4)
    ax.set_ylabel("x (px)")
    ax.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.3), fontsize=6.5)
    axs[1].plot(t, tr["action"][t], color=GREY, lw=0.9)
    axs[1].set_ylim(-1.1, 1.1); axs[1].set_ylabel("action")
    if has_batt:
        axs[2].plot(t, tr["battery"][t], color=GREEN, lw=1.1)
        axs[2].set_ylim(0, 1.05); axs[2].set_ylabel("battery")
    axs[-1].set_xlabel("step")
    fig.align_ylabels(axs)
    return _finish(fig, save_as), axs


# Plot a histogram of policy actions.
def plot_action_hist(results_or_traces, bins=40, figsize=(COL_W, 1.5), save_as=None):
    results = _single(results_or_traces)
    fig, ax = plt.subplots(figsize=figsize)
    for (name, res), c in zip(results.items(), _colors(len(results))):
        if not res["traces"]:
            raise ValueError(f"'{name}' has no traces: run run_episodes(..., record=True).")
        a = np.concatenate([tr["action"] for tr in res["traces"]])
        ax.hist(a, bins=bins, range=(-1, 1), color=c, alpha=0.6, density=True, label=name)
    ax.set_xlabel("action"); ax.set_ylabel("density")
    ax.legend(frameon=False)
    return _finish(fig, save_as), ax


# Plot the distribution of episode returns.
def plot_returns(results, figsize=(COL_W, 1.6), save_as=None):
    results = _single(results)
    data = [[e["return"] for e in r["episodes"]] for r in results.values()]
    fig, ax = plt.subplots(figsize=figsize)
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], _colors(len(data))):
        patch.set_facecolor(c); patch.set_alpha(0.8)
    ax.set_xticks(np.arange(1, len(data) + 1)); ax.set_xticklabels(list(results))
    ax.set_ylabel("episode return")
    return _finish(fig, save_as), ax


# Plot PPO training diagnostic metrics.
def plot_ppo_diagnostics(log, keys=("policy_loss", "value_loss", "entropy", "approx_kl"),
                         steps_key="steps", kl_target=None, figsize=(FULL_W, 1.5), save_as=None):
    keys = [k for k in keys if k in log]
    if not keys:
        raise ValueError("None of the requested keys are in the log.")
    x = np.asarray(log[steps_key], float) / 1e3 if steps_key in log else None
    fig, axs = plt.subplots(1, len(keys), figsize=figsize)
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, keys):
        y = np.asarray(log[k], float)
        ax.plot(x if x is not None else np.arange(len(y)), y, color=BLUE, lw=1.0)
        ax.set_title(k.replace("_", " "))
        if kl_target and "kl" in k:
            ax.axhline(kl_target, color=ORANGE, lw=0.8, ls="--")
        ax.set_xlabel("steps (thousands)" if x is not None else "update")
    fig.tight_layout()
    return _finish(fig, save_as), axs


__all__ = [
    "setup_style", "TorchRecurrentPolicy", "FunctionPolicy", "random_policy",
    "run_episodes", "compare_models", "battery_sweep", "rate", "success_rate", "print_summary",
    "plot_learning_curves", "plot_stage_summary", "plot_outcomes", "plot_success_by",
    "plot_success_vs_speed", "plot_battery_sweep", "plot_episode", "plot_action_hist",
    "plot_returns", "plot_ppo_diagnostics",
]
