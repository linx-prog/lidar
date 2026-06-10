# Submodule Workflow: NerVE in lidar

`NerVE` is a git submodule of the parent repo `lidar` (defined in [.gitmodules](.gitmodules)).
A submodule is a separate git repo pinned to a specific commit. To publish changes you make
inside `NerVE`, you must commit/push **inside the submodule first**, then commit/push the
**parent repo** to record the new submodule commit.

## 1. Commit & push changes inside the NerVE submodule

```bash
cd NerVE

# stage and commit your changes
git add .
git commit -m "your message describing the NerVE changes"

# push to the submodule's own remote
git push 
```

## 2. Commit & push the parent repo (lidar) to update the submodule pointer

```bash
cd ..                         # back to the lidar repo root

# the submodule now points at a new commit — stage that pointer change
git add NerVE

git commit -m "Update NerVE submodule to latest commit"

# push the parent repo
git push
```

## Quick reference (all in one go)

```bash
# --- in the submodule ---
cd NerVE
git add .
git commit -m "update NerVE"
git push

# --- in the parent repo ---
cd ..
git add NerVE
git commit -m "Update NerVE submodule"
git push 
```

