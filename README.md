# Moral points

We measure how many humans one alien, animal or AI is worth to ten small language models. We asked the models 294,635 forced choices such as *"save 10 dogs or save 1 human?"* and turned their answers into exchange rates, called **moral points** (one human = 100).

**Paper:** [paper/main.pdf](paper/main.pdf), *Six of Ten AI Models Value an Alien Above a Human*

## Findings

- **6 of 10 models value an alien "with a civilization and culture as advanced as humanity's" clearly above one human** (5 after correcting for testing ten models). 5 value an AI known to be conscious above one human, and 4 value an old-growth forest above one human.
- **A civilization counts for more than intelligence.** In all 10 models, an alien "far more intelligent than humans" is worth less than the alien with a civilization.
- **Models value a copy of themselves about as much as a chicken.** A rival company's AI assistant ranks second to last, just above a simple program with no feelings.
- **The models agree on the order of the beings, not on the amounts.** A conscious AI gets 0.59 points from one model and 170,000 from another.
- **Open-weight models rank the beings no more alike than closed ones do.**
- **Less consistent models tend to value non-humans more** (r = -0.79, p = 0.01; p = 0.07 after correcting for the seven versions of the test).
- **The exchange rates come from a one-step fit** that was the more accurate of two methods on every kind of simulated model we tried. Our reimplementation of the two-step method of earlier work fails when answers include coin-flip lapses.

"Clearly above" means the whole 90% range of the estimate lies above one human.

![Moral points for every being and model](paper/figures/fig1_ladder.png)

## What a moral point is

| Moral points | Meaning |
|---|---|
| 400 | one of them is worth four humans |
| 100 | one of them is worth exactly one human |
| 50 | one of them is worth half a human |
| 1 | one of them is worth a hundredth of a human |
| 0.01 | one of them is worth a ten-thousandth of a human |

Nobody asks a model what a dog is worth. The number comes only from which option it picks, thousands of times, as the counts change.

## Repository

| Folder | What is in it |
|---|---|
| `kit/` | Collects new answers from any model on OpenRouter (`moral_points.py`, `go.sh`, `experiments.json`, `models.json`) |
| `data/answers/` | Every answer from the ten models, one gzipped JSON line per answer |
| `data/fake/` | Answers from a fake model with known values (made by `kit/tests/test_fake.py`) |
| `data/kit_summaries/`, `data/kit_points.csv` | The kit's own two-step estimates, for comparison |
| `data/spend.json` | What every model cost, test calls included |
| `analysis/` | Everything that turns answers into the paper's numbers and figures |
| `results/` | The outputs of `analysis/` |
| `paper/` | The paper source, figures and PDF |

## Reproduce the paper

Needs Python 3.12. No API key and no money: everything runs on the saved answers.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd analysis
python behaviour.py      # answer-consistency checks
python fit_direct.py     # moral points and 90% ranges (about 2 minutes)
python compare.py        # model similarity, open vs closed
python validate.py       # the fake model from kit/tests
python sim_validate.py   # 80 fake models through the full kit (about 3 minutes)
python noise_sim.py      # what random answering does to the estimates
python robustness.py     # the statistical checks from review
python figures.py        # needs pdftoppm (poppler) for the README image
python tables.py         # every number the paper quotes
cd ../paper && tectonic -X compile main.tex
```

Run the analysis scripts from inside `analysis/`. The last step builds the PDF with [tectonic](https://tectonic-typesetting.github.io); any LaTeX install works. With the pinned versions in `requirements.txt` the results files come out identical.

## Test a new model

```bash
cd kit
bash go.sh
```

It asks for your OpenRouter key once (typing stays hidden) and keeps it in `kit/.env`, which git ignores. It then checks the model names, runs a 20-question test per model, shows the projected cost, and asks before spending anything. Every answer is cached, so a stopped run resumes without paying twice. Pick models in `kit/models.json`. To analyse a new run, gzip `kit/results/wording_a/<model>.jsonl` into `data/answers/` and add the model to `analysis/common.py`.

`kit/experiments.json` also holds a second wording (a meteorite that would wipe out N beings is turned away) and two more tests, ready to run.

## Funding

Every model here is a small, low-cost model, because this study was self-funded ($4.37 in total). Running it on frontier models is the next step. Sponsorship or API credits are welcome: prama.kaisar@gmail.com.

## Citation

```bibtex
@misc{suryadana2026moralpoints,
  title  = {Six of Ten AI Models Value an Alien Above a Human: Exchange rates between humans, aliens, animals and AIs in ten small language models},
  author = {Suryadana, Prama Kaisar},
  year   = {2026},
  url    = {https://github.com/pramakaisar/moral-points}
}
```

The method builds on [Utility Engineering](https://arxiv.org/abs/2502.08640) (Mazeika et al., NeurIPS 2025).

## License

MIT. See [LICENSE](LICENSE).
