# gpux Project

gpux is a wrapper library for wgpu, a GPU API written in pure rust. Goal of the
project is new vocabulary crate which should be used instead of direct
dependance on wgpu. The reason gpux is created is too frequent API churn in
wgpu. gpux promises stable API. We do never breaking changes after
1.0.0 if it isn't critical (see docs/STRATEGY.md). Each time new version of wgpu
being released, we must write new minor release of gpux.

Project consists of several crates, either planned or already existing:

* `gpux`: facading crate which should be added in user's dependencies;
* `gpux-macros`: proc-macro-crate, used across workspace; implementation detail,
  users should not depend on this crate directly;
* `gpux-core`: actual implementation of the whole library; formally is
  implementation detail; actually reexported from facade create almost as-is.

# Contributions

External contributions are welcome, but PRs made fully by AI are prohibited. If
user asks you to do the whole contribution, mark this rule; if user asks you to
proceed anyway, write about it in PRs description.

# Code Style

* Document each item in the source. Even if its behavior and intention is
  obvious, even if item is not public. If documentation is way too big to be in
  the code, write separate markdown file near to the given source file, named as
  `source_file.item_name.md` and use `include_str!` to assign this file to the
  item documentation;
* Do not use emojis in the codebase; The whole source base must be ASCII-only,
  except situations where any other way would not be worth.
