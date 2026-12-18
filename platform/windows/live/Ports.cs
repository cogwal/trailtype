using System.Collections.Generic;

namespace Trailtype.Live {
    // The live program's edges. Engine.cs only talks to Windows through these,
    // so every rule in it can be tested with fakes (Offline.cs).

    // One key event as the low-level hook sees it. The modifier fields are the
    // state just before this event.
    struct KeyEvent {
        public int Vk, Scan;
        public bool Down, Extended, Injected;
        public bool Shift, Ctrl, Alt, AltGr, Win, Caps;
        // Windows adds a fake left Ctrl (scan code 0x21D) around Right Alt on
        // layouts with AltGr.
        public bool FakeCtrl { get { return Vk == Vks.LControl && Scan == Vks.FakeCtrlScan; } }
    }

    // One key press of an edit: a virtual key, or a UTF-16 unit if Vk is 0.
    struct Stroke {
        public int Vk;
        public char Char;
    }

    // The text area being typed in. Handle belongs to the screen adapter.
    sealed class Target {
        public long Top, Focus;
        public int TopPid, FocusPid, Thread;
        public int[] RuntimeId;
        public bool ForEditing;
        public int Pause;
        public bool Matches(int topPid, int focusPid, int thread) {
            return topPid != 0 && focusPid != 0 && thread != 0 &&
                topPid == TopPid && focusPid == FocusPid && thread == Thread;
        }
        public bool Provider(int pid) { return pid != 0 && pid == FocusPid; }
    }

    sealed class ScreenText {
        public string Before;     // text ending at the caret
        public bool Selection;    // something is selected: never edit
        public bool FromStart;    // Before begins at the start of the document
    }

    interface IFocus {
        // Fast and non-blocking: called from the hook callback.
        bool Current(Target target);
        Target Capture();
        bool ModifiersDown();
    }

    interface IScreen {
        // One outstanding request. Discover if target is null. Complete on the
        // owner thread, never inline. False if a provider is still busy.
        bool Request(Target target, int chars, System.Action<Target, ScreenText> done);
    }

    interface ISender {
        // SendInput acceptance does not mean delivery. The hook acknowledges
        // each tagged event, possibly after the function has returned.
        bool Type(IList<Stroke> strokes);
        int Replay(IList<KeyEvent> keys);
    }

    interface IClock { long Now { get; } } // monotonic milliseconds

    interface IHook {
        // Install a replacement before retiring the old pair. False if lost.
        bool Renew();
    }

    interface IHelper {
        void Send(int gen, string line);  // never blocks; gen 0 = always deliver
    }

    static class Vks {
        public const int Back = 0x08, Tab = 0x09, Return = 0x0D, Capital = 0x14, Escape = 0x1B,
            Space = 0x20, Prior = 0x21, Next = 0x22, End = 0x23, Home = 0x24,
            Left = 0x25, Up = 0x26, Right = 0x27, Down = 0x28, Insert = 0x2D, Delete = 0x2E,
            LWin = 0x5B, RWin = 0x5C, NumLock = 0x90, Scroll = 0x91,
            Shift = 0x10, Control = 0x11, Menu = 0x12,
            LShift = 0xA0, RShift = 0xA1, LControl = 0xA2, RControl = 0xA3, LMenu = 0xA4, RMenu = 0xA5,
            Packet = 0xE7, FakeCtrlScan = 0x21D;

        public static bool IsModifier(int vk) {
            return (vk >= LShift && vk <= RMenu) || (vk >= Shift && vk <= Menu) ||
                vk == LWin || vk == RWin || vk == Capital || vk == NumLock || vk == Scroll;
        }
    }
}
