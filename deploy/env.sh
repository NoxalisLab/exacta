#!/usr/bin/env bash
# Source before setting defaults, or run as: bash env.sh ./exacta ...
exacta_aliases() {
  local name key
  for name in "${!EXA_@}"; do
    key=QE_${name#EXA_}
    [[ -v $key ]] || export "$key=${!name}"
  done
}
exacta_aliases
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  exec "$@"
fi
