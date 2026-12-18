/* C ABI smoke test: cc tests/c/smoke.c -Iinclude target/release/libtrailtype_core.a -lpthread -ldl -lm */
#include <stdio.h>
#include <string.h>
#include "trailtype.h"

int main(int argc, char **argv) {
    tt_model *m = tt_model_load(argc > 1 ? argv[1] : "data/model.ttlm");
    if (!m) { fprintf(stderr, "model load failed\n"); return 1; }
    tt_session *s = tt_session_new(m, "us-intl");
    const char *toks[] = {"I", "saw", "teh", "cat", "today", "."};
    int fixed = 0;
    for (int i = 0; i < 6; i++) {
        int n = tt_session_push(s, toks[i]);
        for (int j = 0; j < n; j++) {
            tt_fix f;
            tt_session_fix(s, j, &f);
            printf("fix: %s -> %s (%u tokens back, p=%.4f)\n", f.typed, f.fixed, f.tokens_back, f.posterior);
            if (!strcmp(f.typed, "teh") && !strcmp(f.fixed, "the") && f.tokens_back == 1) fixed = 1;
        }
    }
    tt_session_undo_last(s);
    tt_session_reset(s);
    int again = 0;
    for (int i = 0; i < 6; i++) again += tt_session_push(s, toks[i]);
    printf("after undo, fixes again: %d\n", again);
    /* a fresh session with the learned undo restored must not fix it either */
    tt_session *s2 = tt_session_new(m, "us-intl");
    tt_session_learn_undo(s2, "teh", "the");
    int restored = 0;
    for (int i = 0; i < 6; i++) restored += tt_session_push(s2, toks[i]);
    printf("restored session fixes: %d\n", restored);
    tt_session_free(s2);
    if (restored != 0) return 3;
    tt_session_free(s);
    /* Return at line end: the last word is decided without right context */
    tt_session *s3 = tt_session_new(m, "us-intl");
    const char *line[] = {"see", "you", "tomorow"};
    int pushed = 0, finished = 0;
    for (int i = 0; i < 3; i++) pushed += tt_session_push(s3, line[i]);
    int nf = tt_session_finish(s3);
    for (int j = 0; j < nf; j++) {
        tt_fix f;
        tt_session_fix(s3, j, &f);
        printf("finish fix: %s -> %s (%u back)\n", f.typed, f.fixed, f.tokens_back);
        if (!strcmp(f.fixed, "tomorrow") && f.tokens_back == 0) finished = 1;
    }
    tt_session_free(s3);
    if (pushed != 0 || !finished) return 4;
    tt_model_free(m);
    return (fixed && again == 0) ? 0 : 2;
}
