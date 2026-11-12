# Export the secrets in .env into the current shell:  source scripts/load_env.sh
#
# Lines are NAME=value. Blank lines, comments and names left empty are skipped, so an
# unfilled entry never overrides a credential stored elsewhere. Values are not printed.
if [ -f .env ]; then
  while IFS='=' read -r name value; do
    case "$name" in '' | \#*) continue ;; esac
    if [ -n "$value" ]; then export "$name=$value"; fi
  done < .env
else
  echo "no .env here; copy .env.example to .env and fill it in" >&2
fi
