
<img src="https://github.com/AlabamaASRL/asset_asrl/assets/40646929/ebd03b27-df85-41bb-9cd0-6bfa06c14f26" width="300" height="300" align="center">

# ASSET: Astrodynamics Software and Science Enabling Toolkit

ASSET (Astrodynamics Software and Science Enabling Toolkit) is a modular, extensible library for trajectory design and optimal control.
It uses a custom implementation of vector math formalisms to enable rapid implementation of dynamical systems and automatic differentiation.
The phase object is the core of the optimal control functionality, and by linking multiple phases together, the user can construct scenarios of arbitrary complexity.
A newly developed high performance interior-point optimizer (PSIOPT) is included with the library, which enables quick turnaround from concept to solution.

Development funded by NASA under Grant No. 80NSSC19K1643.

## Download
-----

You can obtain precompiled binaries from pypi using pip.

```
pip install asset-asrl
```

## Documentation
-----

Documentation available at  https://alabamaasrl.github.io/asset_asrl/

## Citation
-----

If you use ASSET in a published work, please cite the following paper: 
```
@inproceedings{Pezent2022,
        author = {James B. Pezent and Jared Sikes and William Ledbetter and Rohan Sood and Kathleen C. Howell and Jeffrey R. Stuart},
        title = {ASSET: Astrodynamics Software and Science Enabling Toolkit},
        booktitle = {AIAA SCITECH 2022 Forum},
        pages = {AIAA 2022-1131},
        year={2022},
        doi = {10.2514/6.2022-1131}
}

 # Pull Request Guidelines (DRAFT)
 
 > Draft for team review. Items marked **TBD** need a decision from maintainers.
 
 ## 1. Before you open a PR
 
 - Open or find an issue describing the bug or feature. Reference it in the PR (e.g. `Closes #47`).
 - For large changes (new solver, API break, build-system change), discuss the design in an issue first.
 - Work on a feature branch, not `master`.
 - Clone with submodules, since `dep/` holds `autodiff`, `eigen`, `fmt`, `pybind11`, and `spdlog`:
   ```bash
   git clone --recursive https://github.com/AlabamaASRL/asset_asrl.git
   # or, after cloning: git submodule update --init --recursive
   ```
 
 ### Pulling the latest `master`
 
 Pull `master` before starting work and again before opening or updating a PR:
 
 ```bash
 git checkout master
 git pull origin master
 git submodule update --init --recursive   # submodule pointers may change on master
 git checkout -b my-feature-branch         # create the branch from up-to-date master
 ```
 
 To bring an existing feature branch up to date:
 
 ```bash
 git checkout my-feature-branch
 git fetch origin
 git rebase origin/master                  # or: git merge origin/master if rebasing is not an option
 git submodule update --init --recursive
 ```
 
 - Resolve conflicts locally, rerun `python asset_asrl/tests/run_tests.py`, then push. After a rebase, use `git push --force-with-lease`, never `--force`.
 - Do not commit merge commits of `master` into your branch unless maintainers ask for it (**TBD**: merge vs. rebase policy).
 
 ## 2. Keep PRs focused
 
 - One logical change per PR. Split refactors from behavior changes.
 - Keep diffs reviewable. Very large PRs (hundreds of files) should be split into stacked PRs or discussed first (**TBD**: maximum size guideline).
 - Do not reformat unrelated code or commit generated artifacts (`build/`, wheels, `test_run.log`).
 
 ## 3. Code quality checks
 
 Run these locally before pushing:
 
 ```bash
 python asset_asrl/tests/run_tests.py
 ```
 
 This runs the Pyflakes check and the Python unit tests. CI runs the same script on `pull_request` events (`.github/workflows/run-asset-tests.yml`).
 
 - **Python:** no unused imports or variables. Pyflakes failures fail the build.
 - **C++:** follow the existing style in `src/` (**TBD**: adopt a `.clang-format` file; none is present on `master`).
 - Do not add lint or formatting tooling in the same PR as functional changes.
 
 ## 4. Tests
 
 - New behavior needs a test in `asset_asrl/tests/` named `test_*.py`.
 - Bug fixes should include a test that fails without the fix.
 - Examples that change numerical results should note expected convergence in the PR description.
 
 ## 5. Platform coverage
 
 CI builds and tests on Linux, macOS, and Windows wheels (`pypi-wheels.yml`, `manylinux-wheels.yml`, `mac-pypi-wheels.yml`). If your change touches build files, `CMakeLists.txt`, or platform-specific code, say which platforms you tested locally in the PR description.
 
 ## 6. Documentation
 
 - Update the Sphinx docs under `doc/` for user-facing changes. Docs build via `fast-docs.yml`.
 - Update `doc/tutorials/Install.rst` if installation steps change.
 
 ## 7. PR description
 
 Include:
 
 - **Summary:** what changed and why, in 2–4 sentences.
 - **Linked issue:** `Closes #…` or `Relates to #…`.
 - **Testing:** commands run and platforms tested.
 - **Breaking changes:** API, build, or behavior changes, if any.
 - **Notes for reviewers:** anything you want reviewed closely.
 
 ## 8. Draft PRs
 
 - Open as a **draft** while work is in progress or while waiting on a design decision.
 - Mark ready for review only when CI passes and the description is complete.
 
 ## 9. Review and merge
 
 - **TBD:** number of required approvals.
 - Address review comments in new commits, or squash before merge if the maintainers prefer (**TBD**: merge strategy).
 - Resolve merge conflicts by rebasing onto `master`. Stale PRs (no activity for 6+ months) may be closed (**TBD**: policy).
 - Author merges only after approval and green CI, unless a maintainer says otherwise (**TBD**).
 
 ## 10. Commit messages
 
 - Use a short imperative subject line (≤72 characters), for example `Add Accelerate sparse solver support`.
 - Explain the why in the body when it isn't obvious.
 - Reference issues in the body or subject (`#47`).
```




