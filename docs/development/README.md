# How ORSS is developed

ORSS is written by AI development agents. An orchestrating agent splits the work into small packages, each with acceptance criteria that a test can check, and gives each to an agent on its own branch. Reviewers that did not write the code check it: for scientific accuracy, for code quality and for robustness, with more review where an error would cost more. The orchestrator checks results with its own tests and merges. The owner makes the decisions that need one, such as scope, licences and downloads, and checks the milestones.

To work on the code yourself, start with [CONTRIBUTING.md](../../CONTRIBUTING.md). The rules that bind all code are in [CLAUDE.md](../../CLAUDE.md).

| Page | What it holds |
|---|---|
| [Status](STATUS.md) | What is built, in review or not verified, and the decision log |
| [Work packages](WORK_PACKAGES.md) | The backlog, with acceptance criteria |
| [Orchestration](ORCHESTRATION.md) | How work is assigned and reviewed |
| [Development plan](DEVELOPMENT_PLAN.md) | The design and roadmap as planned. Parts differ from what was built |
| [Decision records](adr/) | Why the large choices were made |
| [Designs](design/) | Design notes written before building, and [how the Studio looks](design/README.md) |
| [Reviews](reviews/) | Reviews of the whole project |
| [Job runner internals](jobs-internals.md) | How jobs keep state and survive crashes |
| [Rust core](rust.md) | The optional compiled part of the renderer |
| [Releases](releases.md) | The folder of a download, the release workflow and its smoke test. None is published yet |
| [Asset library](ASSET_LIBRARY.md) | The separate repository of 3D models |
