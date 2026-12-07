# Contributing

Issues, questions, corrections and pull requests are welcome.

## Principles
- A claim needs a measurement: give the command, the settings and the output with every number.
- Specify an experiment before running it: the question, a claim with a number, the result that would falsify it, the baseline.
- Label simulated results and synthetic test data as such. Use public datasets for benchmarks where one fits.
- Cite sources for facts about papers, parts and products.
- One change at a time; re-run the tests that passed before.

## Before opening a pull request
- `tools/check.sh` passes (reflex rules, servo bus, board loop; it also runs on every push). A new test that needs no hardware goes into its list.
- If a result changed, update the results table in [README.md](README.md) and the project page (`docs/index.html`) together.
- Do not add run logs, camera recordings, device identifiers, tokens, model files or downloaded datasets (see `.gitignore`).

## Reporting a problem
Use the issue forms. For a number that does not reproduce, include the command and your output.

## Licence
Contributions are accepted under the [MIT License](LICENSE).
