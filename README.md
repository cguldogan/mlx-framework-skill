# MLX Framework Skills

Agent skills that make coding agents (Claude Code, Codex, Droid, …) better at building, testing, and reviewing **iOS and macOS applications that use [Apple MLX](https://github.com/ml-explore/mlx)** — the ML framework for Apple Silicon — via [mlx-swift](https://github.com/ml-explore/mlx-swift) and [mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm).

All content is grounded in the official `ml-explore` source repositories (mlx-swift 0.31.x, mlx-swift-lm 3.x) rather than model training data, which tends to be stale — mlx-swift-lm 3.x in particular introduced breaking API changes that agents frequently get wrong.

## The skills

| Skill | Stage | What it covers |
|-------|-------|----------------|
| [`mlx-development`](skills/mlx-development/SKILL.md) | Development | Project setup (SPM, entitlements, simulator limits), core MLX concepts (lazy evaluation, unified memory), LLM/VLM integration with the current 3.x API, memory management on iOS, SwiftUI streaming patterns, on-device training/LoRA |
| [`mlx-testing`](skills/mlx-testing/SKILL.md) | Test | Unit testing with tiny synthetic models, array assertions with tolerances, deterministic seeding, integration tests that download real models, CI constraints (Apple Silicon, Metal) |
| [`mlx-code-review`](skills/mlx-code-review/SKILL.md) | Code review | Review checklist: eval discipline, memory-limit hygiene, Sendable/concurrency violations, deprecated APIs, 2.x→3.x API misuse, iOS-specific pitfalls |

## Install

### Claude Code

```sh
git clone https://github.com/cguldogan/mlx-framework-skill.git
mkdir -p ~/.claude/skills
ln -s "$(pwd)/mlx-framework-skill/skills/mlx-development" ~/.claude/skills/mlx-development
ln -s "$(pwd)/mlx-framework-skill/skills/mlx-testing" ~/.claude/skills/mlx-testing
ln -s "$(pwd)/mlx-framework-skill/skills/mlx-code-review" ~/.claude/skills/mlx-code-review
```

Or install per-project by symlinking into `<project>/.claude/skills/` instead.

### Codex

```sh
mkdir -p ~/.codex/skills
ln -s "$(pwd)/mlx-framework-skill/skills/mlx-development" ~/.codex/skills/mlx-development
# … same for the other two
```

### Droid

```sh
mkdir -p ~/.agents/skills
ln -s "$(pwd)/mlx-framework-skill/skills/mlx-development" ~/.agents/skills/mlx-development
# … same for the other two
```

## Platform support

MLX requires **Apple Silicon**. Minimums: iOS 17 / macOS 14 (mlx-swift-lm requires iOS 17 / macOS 14; example apps target iOS 17.2+ / macOS 14.2+). **The iOS simulator cannot run MLX** — it lacks the required Metal GPU family; develop UI in the simulator, run inference on a device or with the "Mac (Designed for iPad)" destination.

## Versions

Skill content was verified against:

- `mlx-swift` 0.31.4
- `mlx-swift-lm` main (3.x)
- `mlx` v0.31.2
- `mlx-swift-examples` 2.29.1 (app patterns; note its bundled LLM libraries are the older 2.x API)

## Related

Apple ships a core-MLX skill in [mlx-swift/skills](https://github.com/ml-explore/mlx-swift/tree/main/skills) covering arrays, NN layers, optimizers, and custom kernels in depth. These skills complement it with the LLM/VLM layer, app integration, testing, and review stages.

## License

MIT
