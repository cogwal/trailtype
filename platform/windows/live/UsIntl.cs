using System;
using System.Collections.Generic;

namespace Trailtype.Live {
    // US International as our own table and dead-key machine. ToUnicodeEx is not
    // used: calling it can consume the dead key the user just typed in the other
    // app. The tests compare every entry with Windows' own kbdusx.dll.
    static class UsIntl {
        public const int Layout = unchecked((int)0xF0010409);  // HKL of layout 00020409

        // plain, Shift, AltGr, Shift+AltGr. '\0' = nothing.
        static readonly Dictionary<int, string> keys = new Dictionary<int, string> {
            {'1', "1!\u00A1\u00B9"}, {'2', "2@\u00B2\0"}, {'3', "3#\u00B3\0"}, {'4', "4$\u00A4\u00A3"},
            {'5', "5%\u20AC\0"}, {'6', "6^\u00BC\0"}, {'7', "7&\u00BD\0"}, {'8', "8*\u00BE\0"},
            {'9', "9(\u2018\0"}, {'0', "0)\u2019\0"}, {0xBD, "-_\u00A5\0"}, {0xBB, "=+\u00D7\u00F7"},
            {'Q', "qQ\u00E4\u00C4"}, {'W', "wW\u00E5\u00C5"}, {'E', "eE\u00E9\u00C9"}, {'R', "rR\u00AE\0"},
            {'T', "tT\u00FE\u00DE"}, {'Y', "yY\u00FC\u00DC"}, {'U', "uU\u00FA\u00DA"}, {'I', "iI\u00ED\u00CD"},
            {'O', "oO\u00F3\u00D3"}, {'P', "pP\u00F6\u00D6"}, {0xDB, "[{\u00AB\0"}, {0xDD, "]}\u00BB\0"},
            {'A', "aA\u00E1\u00C1"}, {'S', "sS\u00DF\u00A7"}, {'D', "dD\u00F0\u00D0"}, {'F', "fF\0\0"},
            {'G', "gG\0\0"}, {'H', "hH\0\0"}, {'J', "jJ\0\0"}, {'K', "kK\0\0"}, {'L', "lL\u00F8\u00D8"},
            {0xBA, ";:\u00B6\u00B0"}, {0xDE, "'\"\u00B4\u00A8"}, {0xC0, "`~\0\0"}, {0xDC, "\\|\u00AC\u00A6"},
            {'Z', "zZ\u00E6\u00C6"}, {'X', "xX\0\0"}, {'C', "cC\u00A9\u00A2"}, {'V', "vV\0\0"},
            {'B', "bB\0\0"}, {'N', "nN\u00F1\u00D1"}, {'M', "mM\u00B5\0"}, {0xBC, ",<\u00E7\u00C7"},
            {0xBE, ".>\0\0"}, {0xBF, "/?\u00BF\0"}, {0xE2, "\\|\0\0"}, {Vks.Space, "  \0\0"},
            {0x6A, "**\0\0"}, {0x6B, "++\0\0"}, {0x6D, "--\0\0"}, {0x6E, "..\0\0"}, {0x6F, "//\0\0"},
        };

        // accent + base letters -> composed letters, position by position
        static readonly Dictionary<char, string[]> composed = new Dictionary<char, string[]> {
            {'"', new[] {"aeiouyAEIOU", "\u00E4\u00EB\u00EF\u00F6\u00FC\u00FF\u00C4\u00CB\u00CF\u00D6\u00DC"}},
            {'\'', new[] {"aeiouycAEIOUYC", "\u00E1\u00E9\u00ED\u00F3\u00FA\u00FD\u00E7\u00C1\u00C9\u00CD\u00D3\u00DA\u00DD\u00C7"}},
            {'`', new[] {"aeiouAEIOU", "\u00E0\u00E8\u00EC\u00F2\u00F9\u00C0\u00C8\u00CC\u00D2\u00D9"}},
            {'~', new[] {"aonAON", "\u00E3\u00F5\u00F1\u00C3\u00D5\u00D1"}},
            {'^', new[] {"aeiouAEIOU", "\u00E2\u00EA\u00EE\u00F4\u00FB\u00C2\u00CA\u00CE\u00D4\u00DB"}},
        };

        // The character this key types, or '\0'. dead: it only starts an accent.
        public static char Key(int vk, bool shift, bool altGr, bool caps, out bool dead) {
            dead = false;
            if (vk >= 0x60 && vk <= 0x69) return altGr ? '\0' : (char)('0' + vk - 0x60);
            string s;
            if (!keys.TryGetValue(vk, out s)) return '\0';
            char c = s[(altGr ? 2 : 0) + (shift ? 1 : 0)];
            char other = s[(altGr ? 2 : 0) + (shift ? 0 : 1)];
            // Caps Lock swaps letter pairs only (also \u00E4/\u00C4 on AltGr).
            if (caps && Char.IsLetter(c) && Char.IsLetter(other) &&
                Char.ToUpperInvariant(c) == Char.ToUpperInvariant(other)) c = other;
            dead = !altGr && composed.ContainsKey(c);
            return c;
        }

        // What the app receives for a dead accent followed by c; null = unsure.
        public static string Compose(char accent, char c) {
            if (c == ' ') return accent.ToString();
            var pair = composed[accent];
            int i = pair[0].IndexOf(c);
            if (i >= 0) return pair[1][i].ToString();
            return accent.ToString() + c;
        }
        public static IEnumerable<int> AllKeys { get { return keys.Keys; } }
    }
}
