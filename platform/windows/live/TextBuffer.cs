using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Trailtype.Live {
    // What the user typed since the caret last moved, split into tokens the way
    // the helper expects. Port of platform/macos/app/Sources/Trailtype/
    // TextBuffer.swift; keep the two in step. In memory only, never logged.
    // Offsets are UTF-16 units. US International types no surrogate pairs, so a
    // char is a character here; text read from the screen is never edited.
    sealed class TextBuffer {
        public sealed class Token {
            public string Text;
            public int Start, Id;
            public int End { get { return Start + Text.Length; } }
        }

        int nextId;
        readonly StringBuilder text = new StringBuilder();
        readonly List<Token> tokens = new List<Token>();  // finished tokens, in order
        string current = "";                              // word being typed
        int currentStart;
        // False until we know we are at the start of a word: after a click the
        // next letters may continue a word we can't see.
        bool synced;

        bool lineEnded;
        public string Text { get { return text.ToString(); } }
        public int Length { get { return text.Length; } }
        public List<Token> Tokens { get { return tokens; } }

        public int IndexOf(int id) { return tokens.FindIndex(t => t.Id == id); }
        public static bool IsWordChar(char c) { return Char.IsLetter(c) || Char.IsNumber(c) || c == '_'; }

        public void Reset(bool atWordStart) {
            text.Clear();
            tokens.Clear();
            current = "";
            currentStart = 0;
            synced = atWordStart;
            lineEnded = false;
        }

        public Token EndLine() {
            lineEnded = true;
            if (current.Length == 0) return null;
            Token token = Add(current, currentStart);
            current = "";
            return token;
        }

        public string FinishedContext {
            get { return text.ToString(0, current.Length == 0 ? text.Length : currentStart); }
        }

        // Feed typed characters. Returns the tokens that became finished.
        public List<Token> Type(string s, out bool space) {
            var finished = new List<Token>();
            space = false;
            lineEnded = false;
            foreach (char c in s) {
                if (!synced) {
                    if (Char.IsWhiteSpace(c)) synced = true;
                    continue;
                }
                int at = text.Length;
                text.Append(c);
                if (IsWordChar(c)) {
                    if (current.Length == 0) currentStart = at;
                    current += c;
                    continue;
                }
                if (current.Length > 0) {
                    finished.Add(Add(current, currentStart));
                    current = "";
                }
                if (Char.IsWhiteSpace(c)) space = true;
                else finished.Add(Add(c.ToString(), at));
            }
            return finished;
        }

        Token Add(string s, int start) {
            var t = new Token { Text = s, Start = start, Id = ++nextId };
            tokens.Add(t);
            return t;
        }

        // Backspace. False: deleted past what we know, the context is gone.
        // withdrawn: the first finished token that is being retyped, or 0 (the
        // helper forgets it and all after it). reopen: the caret touches the
        // last finished token, so the next token joins its chunk.
        public bool Backspace(out int withdrawn, out bool reopen) {
            withdrawn = 0;
            reopen = false;
            if (!synced || text.Length == 0) return false;
            char last = text[text.Length - 1];
            if (current.Length > 0) {
                current = current.Substring(0, current.Length - 1);
                text.Length--;
                return true;
            }
            if (Char.IsWhiteSpace(last)) {
                text.Length--;
            } else {
                var t = LastTouching(text.Length);
                if (t == null) return false;
                tokens.RemoveAt(tokens.Count - 1);
                withdrawn = t.Id;
                text.Length--;
                if (IsWordChar(last) && t.Text.Length > 1) {
                    current = t.Text.Substring(0, t.Text.Length - 1);
                    currentStart = t.Start;
                }
            }
            if (current.Length == 0 && text.Length > 0 && !Char.IsWhiteSpace(text[text.Length - 1])) {
                var t = LastTouching(text.Length);
                if (t == null) return false;
                if (IsWordChar(text[text.Length - 1])) {
                    // touching a finished word: typing on extends it
                    tokens.RemoveAt(tokens.Count - 1);
                    withdrawn = t.Id;
                    current = t.Text;
                    currentStart = t.Start;
                }
            }
            int end = current.Length == 0 ? text.Length : currentStart;
            if (end > 0 && !Char.IsWhiteSpace(text[end - 1])) {
                if (LastTouching(end) == null) return false;
                reopen = true;
            }
            return true;
        }

        Token LastTouching(int end) {
            return tokens.Count > 0 && tokens[tokens.Count - 1].End == end ? tokens[tokens.Count - 1] : null;
        }

        public string Span(int first, int last) {
            return text.ToString(tokens[first].Start, tokens[last].End - tokens[first].Start);
        }
        public string From(int start) { return text.ToString(start, text.Length - start); }

        // True if tokens first..last are whole words in running text: space or an
        // opening bracket/quote before, only punctuation up to the next space
        // after. Rules out file names, domains, paths and identifiers.
        public bool IsStandalone(int first, int last) {
            int start = tokens[first].Start;
            if (start > 0 && !Char.IsWhiteSpace(text[start - 1]) &&
                "([{\"'\u201C\u201E\u201A\u2018\u00AB".IndexOf(text[start - 1]) < 0) return false;
            for (int i = tokens[last].End; i < text.Length; i++) {
                if (Char.IsWhiteSpace(text[i])) return true;
                if (IsWordChar(text[i]) || "/\\@".IndexOf(text[i]) >= 0) return false;
            }
            return lineEnded;
        }

        // Reflect an applied edit: tokens first..last now read `with`, split into
        // tokens with new ids. Returns the first and last new id.
        public void Replace(int first, int last, string with, out int firstId, out int lastId) {
            int start = tokens[first].Start, end = tokens[last].End, delta = with.Length - (end - start);
            text.Remove(start, end - start).Insert(start, with);
            var fresh = new List<Token>();
            for (int i = 0; i < with.Length;) {
                int from = i;
                if (IsWordChar(with[i])) while (i < with.Length && IsWordChar(with[i])) i++;
                else if (Char.IsWhiteSpace(with[i++])) continue;
                fresh.Add(new Token { Text = with.Substring(from, i - from), Start = start + from, Id = ++nextId });
            }
            for (int i = last + 1; i < tokens.Count; i++) tokens[i].Start += delta;
            tokens.RemoveRange(first, last - first + 1);
            tokens.InsertRange(first, fresh);
            if (current.Length > 0) currentStart += delta;
            firstId = fresh.Count > 0 ? fresh[0].Id : 0;
            lastId = fresh.Count > 0 ? fresh[fresh.Count - 1].Id : 0;
        }

        // Every UTF-16 unit is one arrow press and one backspace: no surrogate
        // pairs, combining marks, control characters or line breaks.
        public static bool KeySafe(string s) {
            foreach (char c in s) {
                // Restrict key distances to the Latin layout. In particular
                // bidi runs and joined scripts need not move one unit per key.
                if (c > 0x024F && c != '\u2018' && c != '\u2019') return false;
                var k = Char.GetUnicodeCategory(c);
                if (k == UnicodeCategory.Surrogate || k == UnicodeCategory.NonSpacingMark ||
                    k == UnicodeCategory.SpacingCombiningMark || k == UnicodeCategory.EnclosingMark ||
                    k == UnicodeCategory.Control || k == UnicodeCategory.Format ||
                    k == UnicodeCategory.LineSeparator || k == UnicodeCategory.ParagraphSeparator) return false;
            }
            return true;
        }

        // The keys of an edit: left to the end of the word, delete and retype
        // all but the common prefix, right back to where the caret was.
        public static List<Stroke> Strokes(string typed, string wanted, int charsAfter) {
            int same = 0;
            while (same < typed.Length && same < wanted.Length && typed[same] == wanted[same]) same++;
            var keys = new List<Stroke>();
            for (int i = 0; i < charsAfter; i++) keys.Add(new Stroke { Vk = Vks.Left });
            for (int i = same; i < typed.Length; i++) keys.Add(new Stroke { Vk = Vks.Back });
            for (int i = same; i < wanted.Length; i++) keys.Add(new Stroke { Char = wanted[i] });
            for (int i = 0; i < charsAfter; i++) keys.Add(new Stroke { Vk = Vks.Right });
            return keys;
        }
    }
}
