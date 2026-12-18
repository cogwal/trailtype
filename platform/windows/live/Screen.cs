using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Automation;
using System.Windows.Automation.Text;

namespace Trailtype.Live {
    static class Policy {
        // Image names without .exe. No positive list of applications. Reject
        // unidentified processes, console windows and full-screen windows
        // before asking UIA for any element.
        static readonly HashSet<string> denied = new HashSet<string>(StringComparer.OrdinalIgnoreCase) {
            "WindowsTerminal","WindowsTerminalPreview","OpenConsole","conhost","cmd","powershell","pwsh",
            "powershell_ise","wsl","bash","mintty","putty","kitty","wezterm","wezterm-gui","alacritty",
            "warp","ghostty","tabby","ConEmu","ConEmu64","Hyper","SecureCRT","MobaXterm",
            "Code","Code - Insiders","VSCodium","Cursor","devenv","sublime_text","zed","notepad++",
            "idea","idea64","pycharm64","webstorm64","rider64","clion64","goland64","phpstorm64",
            "rustrover64","studio64","datagrip64","rubymine64","fleet","vim","gvim","nvim","emacs",
            "1Password","1Password7","Bitwarden","KeePass","KeePassXC","Dashlane","LastPass","NordPass",
            "Proton Pass","Keeper","Enpass","CredentialUIBroker","LogonUI","consent","LockApp",
            "mstsc","msrdc","msrdcw","RemoteDesktop","WindowsApp","vmconnect","vmware","vmware-view",
            "vmplayer","vmware-vmx","VirtualBox","VirtualBoxVM","qemu-system-x86_64","wfica32","CDViewer",
            "TeamViewer","AnyDesk","RustDesk","vncviewer","tvnviewer","QuickAssist","parsecd",
            "Trailtype" // the preview already edits its own draft
        };
        static readonly Dictionary<string,int> pause = new Dictionary<string,int>(StringComparer.OrdinalIgnoreCase) {
            {"WhatsApp",300}, {"Telegram",300}, {"chrome",120}, {"msedge",120}, {"WINWORD",80}
        };
        public sealed class Window {
            public string Image, Class;
            public bool Elevated;
        }
        static bool Allowed(Window w) {
            return w != null && !String.IsNullOrEmpty(w.Image) && !String.IsNullOrEmpty(w.Class) &&
                !denied.Contains(w.Image) && w.Class != "ConsoleWindowClass" &&
                w.Class != "CASCADIA_HOSTING_WINDOW_CLASS" && w.Class != "TscShellContainerClass" &&
                !w.Elevated;
        }
        public static int? Pause(Window app, Window control, bool full, int layout) {
            if (full || layout != UsIntl.Layout || !Allowed(app) || !Allowed(control)) return null;
            int value;
            return pause.TryGetValue(app.Image, out value) ? value : 30;
        }
        public static bool Full(bool covers, bool maximized, long style) {
            const long Caption = 0x00C00000;
            return covers && !maximized && (style & Caption) != Caption;
        }
        public static bool SafeControl(string name, long style) {
            // ES_PASSWORD and ES_READONLY apply to native Edit and RichEdit.
            return !String.IsNullOrEmpty(name) && (name.IndexOf("edit", StringComparison.OrdinalIgnoreCase) < 0 ||
                (style != 0 && (style & (0x20 | 0x800)) == 0));
        }
        public static bool Editable(object password, bool focused, bool enabled) {
            return password is bool && !(bool)password && focused && enabled;
        }
        // null = unsupported. Mixed, unexpected or contradictory evidence
        // fails closed. For non-standard roles insist on a writable text range.
        public static bool Writable(bool standard, bool rich, object value, object range) {
            if (value != null && (!(value is bool) || (bool)value)) return false;
            if (range != null && (!(range is bool) || (bool)range)) return false;
            return (standard && value != null) || ((standard || rich) && range != null);
        }
    }

    sealed class Desktop : IFocus {
        [StructLayout(LayoutKind.Sequential)]
        struct Rect { public int Left, Top, Right, Bottom; }
        [StructLayout(LayoutKind.Sequential)]
        struct MonitorInfo { public int Size; public Rect Bounds, Work; public int Flags; }
        [StructLayout(LayoutKind.Sequential)]
        struct Gui {
            public int Size, Flags;
            public IntPtr Active, Focus, Capture, Menu, Move, Caret;
            public Rect Area;
        }
        [DllImport("user32")] static extern IntPtr GetForegroundWindow();
        [DllImport("user32")] static extern IntPtr GetAncestor(IntPtr h, int kind);
        public static bool Foreground(IntPtr hwnd) {
            return hwnd != IntPtr.Zero && GetAncestor(hwnd, 2) == GetForegroundWindow();
        }
        [DllImport("user32")] static extern int GetWindowThreadProcessId(IntPtr window, out int pid);
        [DllImport("user32")] static extern bool GetGUIThreadInfo(int thread, ref Gui info);
        [DllImport("user32")] static extern IntPtr GetKeyboardLayout(int thread);
        [DllImport("user32")] static extern bool GetWindowRect(IntPtr window, out Rect bounds);
        [DllImport("user32")] static extern bool IsZoomed(IntPtr window);
        [DllImport("user32")] static extern IntPtr MonitorFromWindow(IntPtr window, int flags);
        [DllImport("user32")] static extern bool GetMonitorInfo(IntPtr monitor, ref MonitorInfo info);
        [DllImport("user32", CharSet=CharSet.Unicode)] static extern int GetClassName(IntPtr hwnd, StringBuilder name, int size);
        [DllImport("user32", EntryPoint="GetWindowLongPtrW")] static extern IntPtr GetStyle(IntPtr hwnd, int index);
        [DllImport("kernel32")] static extern IntPtr OpenProcess(int access, bool inherit, int id);
        [DllImport("kernel32")] static extern bool CloseHandle(IntPtr handle);
        [DllImport("kernel32", CharSet=CharSet.Unicode)]
        static extern bool QueryFullProcessImageName(IntPtr handle, int flags, StringBuilder path, ref int length);
        [DllImport("advapi32")] static extern bool OpenProcessToken(IntPtr process, int access, out IntPtr token);
        [DllImport("advapi32")] static extern bool GetTokenInformation(IntPtr token, int kind, out int value, int size, out int length);
        [DllImport("user32")] static extern short GetAsyncKeyState(int vk);
        [DllImport("user32")] static extern short GetKeyState(int vk);
        public static bool Down(int vk) { return GetAsyncKeyState(vk) < 0; }
        public static bool Caps { get { return (GetKeyState(Vks.Capital) & 1) != 0; } }
        public bool ModifiersDown() {
            return Down(Vks.Shift) || Down(Vks.Menu) || Down(Vks.Control) || Down(Vks.LWin) || Down(Vks.RWin);
        }

        // Field-test mode restricts even discovery to its own edit HWND.
        public IntPtr Only;
        static bool Full(IntPtr top) {
            var info = new MonitorInfo { Size=Marshal.SizeOf(typeof(MonitorInfo)) };
            Rect r;
            return !GetWindowRect(top, out r) || !GetMonitorInfo(MonitorFromWindow(top, 0), ref info) ||
                Policy.Full(r.Left <= info.Bounds.Left && r.Top <= info.Bounds.Top &&
                    r.Right >= info.Bounds.Right && r.Bottom >= info.Bounds.Bottom,
                    IsZoomed(top), GetStyle(top,-16).ToInt64());
        }
        public bool Current(Target t) {
            if (t == null) return false;
            IntPtr top = GetForegroundWindow();
            var gui = new Gui { Size=Marshal.SizeOf(typeof(Gui)) };
            int topPid, focusPid;
            if (top.ToInt64() != t.Top || GetWindowThreadProcessId(top, out topPid) == 0 ||
                !GetGUIThreadInfo(0, ref gui) || gui.Focus.ToInt64() != t.Focus) return false;
            int thread = GetWindowThreadProcessId(gui.Focus, out focusPid);
            return t.Matches(topPid, focusPid, thread) && gui.Active == top && GetAncestor(gui.Focus,2) == top &&
                (Only == IntPtr.Zero || Only == gui.Focus) && gui.Menu == IntPtr.Zero && gui.Move == IntPtr.Zero &&
                (!t.ForEditing || (unchecked((int)GetKeyboardLayout(thread).ToInt64()) == UsIntl.Layout &&
                    !Full(top) && SafeControl(gui.Focus)));
        }
        static string ClassName(IntPtr h) {
            var name = new StringBuilder(256);
            return GetClassName(h, name, name.Capacity) == 0 ? null : name.ToString();
        }

        static bool SafeControl(IntPtr hwnd) {
            return Policy.SafeControl(ClassName(hwnd), GetStyle(hwnd,-16).ToInt64());
        }
        // Native identity only. A physical Return arriving during a drain
        // belongs to the field focused at that instant, even outside Live.
        public Target Capture() {
            IntPtr top = GetForegroundWindow();
            var gui = new Gui { Size=Marshal.SizeOf(typeof(Gui)) };
            if (top == IntPtr.Zero || !GetGUIThreadInfo(0, ref gui) || gui.Focus == IntPtr.Zero) return null;
            int topPid, focusPid;
            if (GetWindowThreadProcessId(top, out topPid) == 0) return null;
            int thread = GetWindowThreadProcessId(gui.Focus, out focusPid);
            var t = new Target { Top=top.ToInt64(), Focus=gui.Focus.ToInt64(), Thread=thread,
                TopPid=topPid, FocusPid=focusPid };
            return Current(t) ? t : null;
        }
        public Target Find() {
            Target t = Capture();
            if (t == null) return null;
            var top = new IntPtr(t.Top);
            var focus = new IntPtr(t.Focus);
            int layout = unchecked((int)GetKeyboardLayout(t.Thread).ToInt64());
            int? pause = Policy.Pause(Inspect(t.TopPid, top), Inspect(t.FocusPid, focus), Full(top), layout);
            if (!pause.HasValue) return null;
            t.ForEditing = true;
            t.Pause = pause.Value;
            return Current(t) ? t : null;
        }
        static Policy.Window Inspect(int pid, IntPtr hwnd) {
            IntPtr process = OpenProcess(0x1000, false, pid), token = IntPtr.Zero;
            if (process == IntPtr.Zero) return null;
            try {
                int elevated, size;
                var path = new StringBuilder(1024);
                int capacity = path.Capacity;
                if (!OpenProcessToken(process, 8, out token) ||
                    !GetTokenInformation(token, 20, out elevated, 4, out size) ||
                    !QueryFullProcessImageName(process, 0, path, ref capacity)) return null;
                string image = Path.GetFileNameWithoutExtension(path.ToString());
                return new Policy.Window { Image=image, Class=ClassName(hwnd), Elevated=elevated != 0 };
            } finally {
                if (token != IntPtr.Zero) CloseHandle(token);
                CloseHandle(process);
            }
        }
    }

    // MTA worker, one request in flight. A hung provider disables further
    // reads without accumulating abandoned threads or blocking the pump.
    sealed class Screen : IScreen {
        readonly Desktop desktop;
        readonly Action<Action> post;
        bool busy;
        public Screen(Desktop desktop, Action<Action> post) { this.desktop=desktop; this.post=post; }

        public bool Request(Target expected, int count, Action<Target,ScreenText> done) {
            if (busy) return false;
            busy = true;
            ThreadPool.QueueUserWorkItem(delegate {
                Target found = null;
                ScreenText text = null;
                try {
                    var t = expected ?? desktop.Find();
                    if (t != null && desktop.Current(t)) {
                        var field = Field(t);
                        if (field != null) {
                            text = Before(field, count);
                            if (desktop.Current(t) && Field(t) != null) found = t;
                        }
                    }
                } catch (Exception) { found = null; text = null; }
                post(delegate { busy=false; done(found, text); });
            });
            return true;
        }

        static AutomationElement Field(Target t) {
            var el = AutomationElement.FocusedElement;
            if (el == null || !t.Provider(el.Current.ProcessId)) return null;
            if (!Policy.Editable(el.GetCurrentPropertyValue(AutomationElement.IsPasswordProperty, true),
                el.Current.HasKeyboardFocus, el.Current.IsEnabled)) return null;
            var id = el.GetRuntimeId();
            if (id == null || id.Length == 0 || (t.RuntimeId != null && !id.SequenceEqual(t.RuntimeId))) return null;
            if (t.RuntimeId == null) t.RuntimeId = id;
            object obj;
            if (!el.TryGetCurrentPattern(TextPattern.Pattern, out obj)) return null;
            var ranges = ((TextPattern)obj).GetSelection();
            return ranges.Length == 1 && Writable(el, ranges[0]) ? el : null;
        }

        static bool Writable(AutomationElement el, TextPatternRange range) {
            var kind = el.Current.ControlType;
            object value = el.GetCurrentPropertyValue(ValuePattern.IsReadOnlyProperty, true);
            object text = range.GetAttributeValue(TextPattern.IsReadOnlyAttribute);
            return Policy.Writable(kind == ControlType.Edit || kind == ControlType.Document,
                kind == ControlType.Custom || kind == ControlType.Group || kind == ControlType.Pane ||
                kind == ControlType.Text, value == AutomationElement.NotSupported ? null : value,
                text == AutomationElement.NotSupported ? null : text);
        }

        static bool Collapsed(TextPatternRange r) {
            return r.CompareEndpoints(TextPatternRangeEndpoint.Start, r, TextPatternRangeEndpoint.End) == 0;
        }
        static ScreenText Before(AutomationElement el, int count) {
            object obj;
            if (!el.TryGetCurrentPattern(TextPattern.Pattern, out obj)) return null;
            var pattern = (TextPattern)obj;
            var ranges = pattern.GetSelection();
            if (ranges.Length != 1 || !Collapsed(ranges[0])) return new ScreenText { Selection=true };
            var caret = ranges[0];
            var left = caret.Clone();
            int moved = left.MoveEndpointByUnit(TextPatternRangeEndpoint.Start, TextUnit.Character, -count);
            bool start = moved > -count &&
                left.CompareEndpoints(TextPatternRangeEndpoint.Start, pattern.DocumentRange, TextPatternRangeEndpoint.Start) == 0;
            if (moved != -count && !start) return null;
            // Do not fall back to ValuePattern or a whole-document read.
            if (!Policy.Editable(el.GetCurrentPropertyValue(AutomationElement.IsPasswordProperty, true),
                                 el.Current.HasKeyboardFocus, el.Current.IsEnabled) || !Writable(el, caret)) return null;
            string s = left.GetText(count + 1);
            var again = pattern.GetSelection();
            if (s == null || s.Length > count || again.Length != 1 || !caret.Compare(again[0]) ||
                !Collapsed(again[0]) || (s.Length == 0 && moved != 0)) return null;
            return new ScreenText { Before=s, FromStart=start };
        }
    }
}
