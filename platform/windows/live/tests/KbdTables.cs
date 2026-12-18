using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Trailtype.Live {
    // Reads the static tables inside Windows' kbdusx.dll (kbd.h structures, x64).
    // Pure data: it neither asks for nor changes any keyboard state.
    sealed class KbdTables {
        [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
        static extern IntPtr LoadLibraryEx(string name, IntPtr file, int flags);
        [DllImport("kernel32", CharSet = CharSet.Ansi)]
        static extern IntPtr GetProcAddress(IntPtr module, string name);
        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        delegate IntPtr Descriptor();

        public struct Row { public int Attributes; public char[] Chars; public char[] Dead; }
        public readonly Dictionary<int, Row> Rows = new Dictionary<int, Row>();
        public readonly Dictionary<int, char> Composed = new Dictionary<int, char>();  // accent<<16 | base
        readonly int[] column = new int[8];  // Shift 1, Ctrl 2, Alt 4 -> column

        public KbdTables(string dll) {
            IntPtr module = LoadLibraryEx(dll, IntPtr.Zero, 0x800);  // System32 only
            if (module == IntPtr.Zero) throw new InvalidOperationException("cannot load " + dll);
            var get = (Descriptor)Marshal.GetDelegateForFunctionPointer(
                GetProcAddress(module, "KbdLayerDescriptor"), typeof(Descriptor));
            IntPtr root = get();
            IntPtr mods = Marshal.ReadIntPtr(root, 0), tables = Marshal.ReadIntPtr(root, 8),
                dead = Marshal.ReadIntPtr(root, 16);
            int max = Marshal.ReadInt16(mods, 8);
            for (int i = 0; i < 8; i++) column[i] = i <= max ? Marshal.ReadByte(mods, 10 + i) : 15;
            for (; Marshal.ReadIntPtr(tables) != IntPtr.Zero; tables += 16) {
                int n = Marshal.ReadByte(tables, 8), size = Marshal.ReadByte(tables, 9), last = 0;
                for (IntPtr p = Marshal.ReadIntPtr(tables); Marshal.ReadByte(p) != 0; p += size) {
                    var chars = new char[n];
                    for (int i = 0; i < n; i++) chars[i] = (char)(ushort)Marshal.ReadInt16(p, 2 + 2 * i);
                    int vk = Marshal.ReadByte(p);
                    if (vk == 0xFF) {  // the dead characters of the row above
                        var row = Rows[last];
                        row.Dead = chars;
                        Rows[last] = row;
                    } else {
                        last = vk;
                        if (!Rows.ContainsKey(vk)) Rows[vk] = new Row { Attributes = Marshal.ReadByte(p, 1), Chars = chars };
                    }
                }
            }
            for (int both; (both = Marshal.ReadInt32(dead)) != 0; dead += 8)
                Composed[both] = (char)(ushort)Marshal.ReadInt16(dead, 4);
        }

        public char Key(int vk, bool shift, bool altGr, bool caps, out bool dead) {
            dead = false;
            Row row;
            if (!Rows.TryGetValue(vk, out row)) return '\0';
            if (caps && (row.Attributes & (altGr ? 4 : 1)) != 0) shift = !shift;  // CAPLOK, CAPLOKALTGR
            int c = column[(shift ? 1 : 0) | (altGr ? 6 : 0)];
            if (c >= row.Chars.Length) return '\0';
            char ch = row.Chars[c];
            if (ch == '\uF000' || ch == '\uF002') return '\0';
            if (ch != '\uF001') return ch;
            dead = true;
            return row.Dead[c];
        }

        // As Windows does it: the composed character, or both characters.
        public string Compose(char accent, char c) {
            char x;
            return Composed.TryGetValue(accent << 16 | c, out x) ? x.ToString() : accent.ToString() + c;
        }
    }
}
