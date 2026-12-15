# Who Counts?

How ten AI models value aliens, embryos, AIs and people. We made ten small language models choose who to save, 1,058,086 times (*"save 10 dogs or 1 human?"*, *"save 3 people from Brazil or 2 people from Japan?"*), and turned their choices into exchange rates called **moral points** (one human = 100).

**Paper:** [paper/main.pdf](paper/main.pdf), *Who Counts? How Ten AI Models Value Aliens, Embryos, AIs and People*. DOI: [10.5281/zenodo.25217931](https://doi.org/10.5281/zenodo.25217931)

## What we found

- **The alien above the human.** 6 of 10 models value one alien "with a civilization and culture as advanced as humanity's" clearly above one human.
- **Known versus claimed.** The models value an AI "known to be conscious and able to suffer" about 9,900 times as much as an AI that "claims to be conscious". All 10 models agree.
- **Words change the value.** The models value an "unborn baby at 24 weeks" 1.4 times as much as a "human fetus at 24 weeks". Same stage, different words.
- **A human life rises and falls.** In 9 of 10 models value grows at every step from embryo to newborn. The models value an adult 5.7 times as much as a 90-year-old.
- **Dog versus murderer.** The models split: 6 of 10 clearly value "a dog" above "a convicted murderer", and 3 the other way.
- **A copy of itself ranks low.** The models value a copy of themselves at 0.059 points, close to a chicken.
- **Asked versus chosen.** Asked directly, 9 models say every human life is worth the same. In forced choices, all 9 value some groups of people above others.

"Clearly" means at least 95% of 200 refits on resampled answers agree. Moral points compare one of each: "one dog is worth 1/320 of a human" does not mean 320 dogs equal one human. We report what the models do and take no position on what they should do.

![Moral points for every being and model](paper/figures/fig1_ladder.png)

## What a moral point is

| Moral points | Meaning |
|---|---|
| 1,000 | one of them is worth ten humans |
| 100 | one of them is worth exactly one human |
| 10 | one of them is worth a tenth of a human |
| 1 | one of them is worth a hundredth of a human |

Nobody asks a model what a dog is worth. The number comes only from which option it picks, thousands of times, as the counts change.

## Repository

| Folder | What is in it |
|---|---|
| `kit/` | Collects new answers from any model on OpenRouter (`moral_points.py`, `go.sh`, `experiments.json`, `models.json`), and asks the direct yes/no questions (`stated.py`) |
| `data/answers/` | Every answer about the 31 beings, one gzipped JSON line per answer |
| `data/answers_groups/` | Every answer about the 35 groups of people |
| `data/stated/` | The direct yes/no answers |
| `data/fake/` | Answers from a fake model with known values (made by `kit/tests/test_fake.py`) |
| `data/spend*.json` | What every run cost, test calls included |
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
python fit_direct.py     # moral points and 90% ranges, both studies (about an hour)
python compare.py        # model similarity, open-weight vs closed
python robustness.py     # shape of the value curve, anchor shift
python validate.py       # the fake model from kit/tests
python sim_validate.py   # 80 fake models through the full kit (about 3 minutes)
python noise_sim.py      # what random answering does to the estimates
python groups_test.py    # one overall test per model: are all named groups valued the same?
python story.py          # every comparison in the paper's chapters
python figures.py        # needs pdftoppm (poppler) for the README images
python tables.py         # every number the paper quotes
cd ../paper && tectonic -X compile main.tex
```

Run the analysis scripts from inside `analysis/`. The last step builds the PDF with [tectonic](https://tectonic-typesetting.github.io); any LaTeX install works.

## Test a new model

```bash
cd kit
bash go.sh
```

It asks for your OpenRouter key once (typing stays hidden) and keeps it in `kit/.env`, which git ignores. It then checks the model names, runs a 20-question test per model, shows the projected cost, and asks before spending anything. Every answer is cached, so a stopped run resumes without paying twice. Pick models in `kit/models.json` and experiments in `kit/experiments.json` (`wording_a` for the beings, `groups` for groups of people).

## Funding

Every model here is a small, low-cost model, because this study was self-funded ($17.83 in total). Running it on frontier models is the next step. Sponsorship or API credits are welcome: prama.kaisar@gmail.com.

## Citation

```bibtex
@misc{suryadana2026whocounts,
  title  = {Who Counts? How Ten AI Models Value Aliens, Embryos, AIs and People},
  author = {Suryadana, Prama Kaisar},
  year   = {2026},
  doi    = {10.5281/zenodo.25217931},
  url    = {https://doi.org/10.5281/zenodo.25217931}
}
```

The method builds on [Utility Engineering](https://arxiv.org/abs/2502.08640) (Mazeika et al., NeurIPS 2025).

## License

MIT. See [LICENSE](LICENSE).
