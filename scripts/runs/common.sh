# Shared helpers for the job scripts (sourced). Runs inside the container.
# set_commit: record the repository commit at the start of EACH job, marked
# "-dirty" if code, configs or scripts have uncommitted changes (documentation edits do not count).
set_commit() {
  local g="git -c safe.directory=/workspace -C /workspace" c
  c="$($g rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  if [[ -n "$($g status --porcelain --untracked-files=no -- third_party src configs scripts tests docker 2>/dev/null)" ]]; then
    c="${c}-dirty"
  fi
  export GIT_COMMIT="$c"
}
