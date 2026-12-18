/* Trailtype core C API. UTF-8 strings, NUL-terminated.
 * A tt_model must outlive every tt_session created from it.
 * Sessions are not thread-safe; use one per text field, from one thread. */
#ifndef TRAILTYPE_H
#define TRAILTYPE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct TtModel tt_model;
typedef struct TtSession tt_session;

typedef struct {
    uint32_t tokens_back;   /* tokens pushed after the fixed one (0 = last pushed) */
    const char *typed;      /* valid until the next call that changes the session */
    const char *fixed;
    double posterior;
} tt_fix;

tt_model *tt_model_load(const char *path);          /* NULL on failure */
void tt_model_free(tt_model *m);

tt_session *tt_session_new(const tt_model *m, const char *layout);  /* "us", "us-intl", "de" */
void tt_session_free(tt_session *s);
void tt_session_reset(tt_session *s);               /* caret moved / focus changed */

/* Push one finished token (word or punctuation). Returns number of fixes to
 * apply now (read with tt_session_fix), or -1 on error. */
int tt_session_push(tt_session *s, const char *token);
int tt_session_fix(const tt_session *s, int i, tt_fix *out);   /* 0 on success */

/* The line ended (Return): decide all words not yet decided. Returns the
 * number of fixes like tt_session_push; tokens_back counts from the last token. */
int tt_session_finish(tt_session *s);

/* Undo the most recent fix and learn from it. 0 ok, 1 nothing to undo. */
int tt_session_undo_last(tt_session *s);

/* Restore a learned undo at startup (from the local personal store). */
int tt_session_learn_undo(tt_session *s, const char *typed, const char *fixed);

#ifdef __cplusplus
}
#endif
#endif
