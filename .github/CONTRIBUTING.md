# gpux Contribution Guide

Hello! Thank you to contributing to our project. There are several "tips and
tricks (TM)" which would be helpful for you.

There they are, structured depending on your hypothetical goals.

## Report a bug

You should create an issue using our bug report template. Don't forget to mark
your intention to close the issue. Next steps described below.

## Close the issue

Fork the repo and apply your changes. We require strong compliance of the
conventional commits with these prefixes:

- `add`: widening the API surface;
- `rem`: narrowing the API surface;
- `fix`: bugfix without effect on API surface;
- `rep`: things related to repository itself: CI, maintenance, IOW chore;
- `chk`: tests: unit, integration, trybuild and so on;
- `sqh`: not allowed in PRs; appears when maintainers squash set of commits;
- `wip`: refactoring and things which are not bugfixes and doesn't touch API.

## Propose your changes

Create a pull request in our repository; we provide convenient PR template. Fill
it and send your PR; our maintainer(s) would review it as soon as possible.

## Report a vulnerability / soundless / other security problem

See [Security Guide](SECURITY.md).
