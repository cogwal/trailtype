# Last word before Return

The shared A0 baseline used fill-word 953735f. Bfinal9ca used 9ca5c7a with
`TT_RETURN_WORD=1 TT_NONWORD_GATE=1 TT_KNOWN_REWRITES=0`. The latter two
settings restore main's gates for comparison. The measured configuration
requires all three overrides on this branch. The final-word score is opt-in
on Metal with staged line fixing. CPU builds retain the ordinary score.

Both used Qwen3 1.7B Q8_0 and the shared replay script with
`--gpu 99 --modes full --protocol --staged --line-fix --return-ms 95 --pace 150`.
The timed candidate sets ran alone. The large clean set ran in the separate
low-priority lane and could overlap other work. Recheck it in isolation at
integration. Return columns measure key to D in microseconds.

The last-word metric checks the exact final whitespace chunk, punctuation
included. Baseline counts were recovered by matching ordered edits to
nonoverlapping input spans. All possible assignments agreed. The candidate
counts them directly and records all staged decoder calls during F. The
baseline did not record those calls separately, so a decode delta is unknown.
