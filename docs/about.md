# What is Basalt-Ampere

Basalt is a local inference engine for large language models. **Basalt-Ampere** is this repository's fork of it, targeting
NVIDIA Ampere GPUs (`sm_86`, RTX 30-series) on Linux and Windows x64. Its base is Basalt-Ada, an `sm_89` fork of upstream
Basalt v0.10.0; this fork retargets the engine to Ampere and keeps the engine, the server and the docs of that base.
What does not fit in VRAM — the experts of a mixture-of-experts model — lives in system RAM, on peer GPUs or in a tier on
disk, and more cards can help as peers or a layer split. The server speaks the OpenAI and Anthropic APIs and comes with a
[web console](console.md): live numbers, a request monitor, a benchmark, and a chat with Salty, the assistant that reads
the running server and these docs.

Each model is one `.basalt` file; [models](models/index.md) lists the ones Basalt runs and what each supports. To start, see
[running](running.md) and [configuration](configuration/index.md). Which GPUs the fork builds and runs on is described in
[platforms](platforms.md).

## Who founded and builds Basalt

Basalt was founded by Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)). It is built today by him together with its
[contributors](https://github.com/jesdga95/basalt/graphs/contributors) and the community: people who send pull requests,
report issues, and share benchmark runs from their own cards ([community runs](community.md)).

It started from [Strata](https://github.com/Niko1221/Strata)'s code in October 2026, has since been almost entirely rewritten, and
adapts work from other open projects; the README's Credits and `THIRD_PARTY_LICENSES` name them.

This fork's base, Basalt-Ada, is KurrynDev13's fork of Basalt v0.10.0; Basalt-Ampere carries that base on to Ampere `sm_86`
and is maintained in its own repository.

## Where to find Basalt-Ampere

- Code and issues: [github.com/alexey-nobody/Basalt-Ampere](https://github.com/alexey-nobody/Basalt-Ampere)
- Releases: none yet — build from source ([platforms](platforms.md#release-archives))
- Upstream Basalt: [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt), [basaltllm.com](https://basaltllm.com),
  [Discord](https://discord.gg/HMakYWw9G6)
- Contributing: [AGENTS.md](https://github.com/alexey-nobody/Basalt-Ampere/blob/main/AGENTS.md) and
  [CONTRIBUTING.md](https://github.com/alexey-nobody/Basalt-Ampere/blob/main/CONTRIBUTING.md)

Basalt is MIT-licensed.
