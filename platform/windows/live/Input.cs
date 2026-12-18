using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Trailtype.Live {
    // x64 INPUT contains a 32-byte union at offset 8.
    sealed class Input : ISender {
        public static readonly IntPtr Edit = new IntPtr(0x54541001);
        public static readonly IntPtr ReplayTag = new IntPtr(0x54541002);
        public static readonly IntPtr Fixture = new IntPtr(0x54541003);

        [StructLayout(LayoutKind.Explicit, Size=40)]
        struct Native {
            [FieldOffset(0)] public int Type;
            [FieldOffset(8)] public ushort Vk;
            [FieldOffset(10)] public ushort Scan;
            [FieldOffset(12)] public int Flags;
            [FieldOffset(24)] public IntPtr Tag;
        }
        [DllImport("user32")] static extern int SendInput(int count, Native[] events, int size);

        static Native Key(int vk, int scan, bool extended, bool up, IntPtr tag) {
            return new Native { Type=1, Vk=(ushort)vk, Scan=(ushort)scan, Tag=tag,
                Flags=(extended ? 1 : 0) | (up ? 2 : 0) | (vk == 0 ? 4 : 0) };
        }

        public bool Type(IList<Stroke> strokes) {
            var events = new Native[strokes.Count * 2];
            int i = 0;
            foreach (var k in strokes) {
                bool extended = k.Vk == Vks.Left || k.Vk == Vks.Right;
                events[i++] = Key(k.Vk, k.Char, extended, false, Edit);
                events[i++] = Key(k.Vk, k.Char, extended, true, Edit);
            }
            int sent = SendInput(i, events, 40);
            if ((sent & 1) != 0) SendInput(1, new[] {events[sent]}, 40); // release partial pair
            return sent == i;
        }
        public int Replay(IList<KeyEvent> keys) {
            var events = new Native[keys.Count];
            int i = 0;
            foreach (var e in keys)
                events[i++] = Key(e.Vk == Vks.Packet ? 0 : e.Vk, e.Scan, e.Extended, !e.Down, ReplayTag);
            return SendInput(i, events, 40);
        }
        public bool TestLetter(int vk) {
            var events = new[] {Key(vk,0,false,false,Fixture), Key(vk,0,false,true,Fixture)};
            int sent = SendInput(2, events, 40);
            if (sent == 1) SendInput(1, new[] {events[1]}, 40);
            return sent == 2;
        }
    }

    // GetAsyncKeyState excludes swallowed keys. Track both sides separately
    // through replay so releasing one Ctrl cannot hide the other from F10.
    sealed class Chords {
        readonly Func<int,bool> down;
        readonly HashSet<int> pressed = new HashSet<int>();
        bool tracking, toggleDown, exitDown;
        int holdId;
        public Chords(Func<int,bool> down) { this.down = down; }
        bool IsDown(int vk) { return tracking ? pressed.Contains(vk) : down(vk); }
        public bool Filter(Engine engine, KeyEvent key) {
            if (!engine.Holding || holdId != engine.HoldId) tracking = false;
            key.Ctrl = IsDown(Vks.LControl) || IsDown(Vks.RControl);
            key.Shift = IsDown(Vks.LShift) || IsDown(Vks.RShift);
            key.AltGr = IsDown(Vks.RMenu);
            key.Alt = key.AltGr || IsDown(Vks.LMenu);
            key.Win = IsDown(Vks.LWin) || IsDown(Vks.RWin);
            if (!key.Injected && (key.Vk == 0x79 || key.Vk == 0x7A)) {
                bool toggle = key.Vk == 0x7A;
                bool latched = toggle ? toggleDown : exitDown;
                if (latched || (key.Down && key.Shift && key.Ctrl && !key.Alt && !key.Win)) {
                    if (toggle) toggleDown = key.Down;
                    else exitDown = key.Down;
                    if (!latched) {
                        if (toggle) engine.Toggle();
                        else engine.RequestExit();
                    }
                    return true;
                }
            }
            if (!engine.Key(key)) return false;
            if (!tracking) {
                pressed.Clear();
                for (int vk=Vks.LShift; vk<=Vks.RMenu; vk++) if (down(vk)) pressed.Add(vk);
                if (key.Win) {
                    if (down(Vks.LWin)) pressed.Add(Vks.LWin);
                    if (down(Vks.RWin)) pressed.Add(Vks.RWin);
                }
                tracking = true;
                holdId = engine.HoldId;
            }
            if (Vks.IsModifier(key.Vk)) {
                if (key.Down) pressed.Add(key.Vk);
                else pressed.Remove(key.Vk);
            }
            return true;
        }
    }

    sealed class Hooks : IHook, IDisposable {
        [StructLayout(LayoutKind.Sequential)]
        struct Raw { public int Vk, Scan, Flags, Time; public IntPtr Tag; }
        delegate IntPtr Proc(int code, IntPtr message, IntPtr data);
        delegate void EventProc(IntPtr hook, int kind, IntPtr hwnd, int obj, int child, int thread, int time);
        [DllImport("user32")] static extern IntPtr SetWindowsHookEx(int type, Proc proc, IntPtr module, int thread);
        [DllImport("user32")] static extern bool UnhookWindowsHookEx(IntPtr hook);
        [DllImport("user32")] static extern IntPtr CallNextHookEx(IntPtr hook, int code, IntPtr message, IntPtr data);
        [DllImport("kernel32")] static extern IntPtr GetModuleHandle(string name);
        [DllImport("user32")] static extern IntPtr SetWinEventHook(int min, int max, IntPtr module,
            EventProc proc, int pid, int thread, int flags);
        [DllImport("user32")] static extern bool UnhookWinEvent(IntPtr hook);

        readonly Proc keyboard, mouse;
        readonly EventProc change;
        readonly List<IntPtr> events = new List<IntPtr>();
        readonly Desktop desktop;
        IntPtr keys, clicks;
        Engine engine;
        readonly Chords chords = new Chords(Desktop.Down);
        public bool FieldCancelled;
        public Target FixtureTarget;

        public Hooks(Desktop desktop) {
            this.desktop = desktop;
            keyboard = Keyboard;
            mouse = Mouse;
            change = Change;
        }
        public void Start(Engine e) {
            engine = e;
            foreach (int kind in new[] {3, 0x8005, 0x800B}) {
                var h = SetWinEventHook(kind, kind, IntPtr.Zero, change, 0, 0, 0);
                if (h == IntPtr.Zero) throw new InvalidOperationException();
                events.Add(h);
            }
            Renew();
        }
        public bool Renew() {
            IntPtr module = GetModuleHandle(null);
            IntPtr k = SetWindowsHookEx(13, keyboard, module, 0);
            IntPtr m = SetWindowsHookEx(14, mouse, module, 0);
            if (k == IntPtr.Zero || m == IntPtr.Zero) {
                if (k != IntPtr.Zero) UnhookWindowsHookEx(k);
                if (m != IntPtr.Zero) UnhookWindowsHookEx(m);
                throw new InvalidOperationException();
            }
            bool ok = keys == IntPtr.Zero || UnhookWindowsHookEx(keys);
            if (clicks != IntPtr.Zero && !UnhookWindowsHookEx(clicks)) ok = false;
            keys = k;
            clicks = m;
            return ok;
        }
        public void Dispose() {
            if (keys != IntPtr.Zero) UnhookWindowsHookEx(keys);
            if (clicks != IntPtr.Zero) UnhookWindowsHookEx(clicks);
            foreach (var h in events) UnhookWinEvent(h);
            keys = clicks = IntPtr.Zero;
            events.Clear();
        }

        void Change(IntPtr hook, int kind, IntPtr hwnd, int obj, int child, int thread, int time) {
            try {
                if (kind == 0x800B) {
                    if (obj == -8 && Desktop.Foreground(hwnd)) engine.CaretChanged();
                } else if (kind == 3 || Desktop.Foreground(hwnd)) engine.FocusChanged();
            } catch (Exception) { engine.Fail(); }
        }
        IntPtr Mouse(int code, IntPtr message, IntPtr data) {
            int m = message.ToInt32();
            if (code >= 0 && (m == 0x201 || m == 0x204 || m == 0x207 || m == 0x20B)) {
                try { engine.FocusChanged(); } catch (Exception) { engine.Fail(); }
            }
            return CallNextHookEx(IntPtr.Zero, code, message, data);
        }
        IntPtr Keyboard(int code, IntPtr message, IntPtr data) {
            if (code >= 0) {
                try {
                    if (Filter((Raw)Marshal.PtrToStructure(data, typeof(Raw)))) return new IntPtr(1);
                } catch (Exception) { engine.Fail(); }
            }
            return CallNextHookEx(IntPtr.Zero, code, message, data);
        }

        bool Filter(Raw raw) {
            bool down = (raw.Flags & 128) == 0, injected = (raw.Flags & 16) != 0;
            if (injected && raw.Tag == Input.Edit) return !engine.AcceptEdit(down);
            if (injected && raw.Tag == Input.ReplayTag) return !engine.AcceptReplay(raw.Vk,down);
            if (injected && raw.Tag == Input.Fixture) {
                if (FixtureTarget == null || FieldCancelled || !desktop.Current(FixtureTarget)) return down;
                injected = false; // only the attended fixture enters normal observation
            } else if (down && desktop.Only != IntPtr.Zero) FieldCancelled = true;

            return chords.Filter(engine,new KeyEvent {
                Vk=raw.Vk, Scan=raw.Scan, Down=down, Extended=(raw.Flags & 1) != 0, Injected=injected,
                Caps=Desktop.Caps
            });
        }
    }
}
