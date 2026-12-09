# Q-Learning from Text Observations

How does the representation of an observation affect an agent's ability to handle new wording? This project compares tabular Q-learning, linear Q-learning, and a deep Q-network on an original relay task. The agent reads a status message and must inspect the relay, set the requested mode, and send a signal along the requested route.

## Results

These are mean success rates over seeds 7, 42, and 123 after **1,800 environment interactions** per learned agent. Each policy receives the same evaluation starts within each wording condition, with 200 episodes per seed.

| Agent | Familiar wording | Held-out paraphrases |
| --- | ---: | ---: |
| Random | 8.7% | 8.7% |
| Exact-text tabular Q-learning | 100% | 8.7% |
| Bag-of-words linear Q-learning | 100% | 100% |
| Bag-of-words DQN | 100% | 100% |

The exact-text agent learned the familiar messages quickly. On a previously unseen message, its action values tie and it selects a command at random. The two word-based agents transfer because the paraphrases preserve the words for the phase, mode, and route. The benchmark isolates this controlled wording change on one task.

![Success rates by training interactions. The shaded bands show the range across three seeds.](results/learning_curves.png)

[Per-seed metrics](results/learning_curves.csv)

## Run the benchmark

Use Python 3.10 or newer from the project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
```

The CSV records success and discounted return during training. To run a short smoke check and generate the benchmark plot, use these commands.

```bash
python benchmark.py --steps 80 --interval 40 --seeds 7 --eval-episodes 20 --output outputs/quick.csv
python plot_results.py outputs/quick.csv outputs/quick.png
python -m unittest discover -s tests -v
```

The reported run used NumPy 2.3.5 and PyTorch 2.6.0 on CPU.

## Experimental design

- **State and actions.** All agents see the same text and choose among the same seven complete commands. Incorrect commands incur a step penalty. An episode ends after a successful transmission or eight steps.
- **Representations.** The tabular agent uses full message strings as keys. The linear and deep agents use normalized binary word features. Their vocabulary comes from the two training templates.
- **Learning.** Training uses ε-greedy exploration with ε = 0.25 and discount factor 0.95. The DQN estimates one action value per complete command and uses experience replay and a target network.
- **Evaluation.** Greedy policies use random tie breaking and frozen parameters. Two evaluation templates differ in phrasing but share the task keywords. Evaluation interactions are excluded from the training budget.
