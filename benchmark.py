"""Compare text Q-learning agents on familiar wording and novel paraphrases."""

import argparse
import csv
from pathlib import Path
import random
import statistics

import numpy as np
import torch

from agents import DeepQ, GAMMA, LinearQ, TabularQ
from relay import BagOfWords, COMMANDS, Relay, TEST_TEMPLATES, TRAIN_TEMPLATES


CONDITIONS = {"familiar": TRAIN_TEMPLATES, "paraphrased": TEST_TEMPLATES}
ACTION_COUNT = len(COMMANDS)


def greedy(agent, observation, rng):
    values = agent.values(observation)
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


def evaluate(agent, seed, episodes, templates):
    environment = Relay(seed + 10000, templates)
    rng = random.Random(seed + 20000)
    success = 0
    returns = []
    for _ in range(episodes):
        observation = environment.reset()
        total = 0.0
        discount = 1.0
        while not environment.done:
            action = rng.randrange(ACTION_COUNT) if agent is None else greedy(agent, observation, rng)
            transition = environment.step(action)
            total += discount * transition.reward
            discount *= GAMMA
            observation = transition.observation
        success += transition.succeeded
        returns.append(total)
    return success / episodes, statistics.mean(returns)


def train(agent, seed, steps, interval, evaluate_at):
    environment = Relay(seed)
    rng = random.Random(seed + 1)
    observation = environment.reset()
    for step in range(1, steps + 1):
        if rng.random() < 0.25:
            action = rng.randrange(ACTION_COUNT)
        else:
            action = greedy(agent, observation, rng)
        transition = environment.step(action)
        agent.learn(observation, action, transition.reward, transition.observation, transition.done)
        observation = environment.reset() if transition.done else transition.observation
        if step % interval == 0 or step == steps:
            evaluate_at(agent, step)


def benchmark(steps, interval, seeds, episodes):
    encoder = BagOfWords()
    results = []
    for seed in seeds:
        candidates = {
            "Random": None,
            "Tabular Q": TabularQ(ACTION_COUNT),
            "Linear Q": LinearQ(encoder, ACTION_COUNT),
            "DQN": DeepQ(encoder, ACTION_COUNT, seed),
        }
        for model, candidate in candidates.items():
            def record(agent, step):
                for condition, templates in CONDITIONS.items():
                    success, mean_return = evaluate(agent, seed, episodes, templates)
                    results.append({
                        "agent": model, "seed": seed, "training_steps": step,
                        "wording": condition, "eval_episodes": episodes,
                        "success_rate": success, "mean_discounted_return": mean_return,
                    })

            if candidate is None:
                record(None, steps)
            else:
                train(candidate, seed, steps, interval, record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("outputs/learning_curves.csv"))
    args = parser.parse_args()
    if min(args.steps, args.interval, args.eval_episodes) < 1:
        parser.error("Steps, interval, and evaluation episodes must be positive")
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers")

    torch.set_num_threads(1)
    rows = benchmark(args.steps, args.interval, args.seeds, args.eval_episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    models = dict.fromkeys(row["agent"] for row in rows)
    print(f"Mean over {len(args.seeds)} seeds at {args.steps:,} training interactions per learned agent")
    for model in models:
        for condition in CONDITIONS:
            subset = [row for row in rows if (row["agent"], row["wording"], row["training_steps"])
                      == (model, condition, args.steps)]
            mean_success = statistics.mean(row["success_rate"] for row in subset)
            mean_return = statistics.mean(row["mean_discounted_return"] for row in subset)
            print(f"{model:10} {condition:12} success={mean_success:.1%}  discounted return={mean_return:+.3f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
