using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

namespace Trailtype.Live {
    sealed class Clock : IClock {
        readonly Stopwatch watch = Stopwatch.StartNew();
        public long Now { get { return watch.ElapsedMilliseconds; } }
    }

    // At most one wake in flight. Job callbacks and Engine.Tick always run
    // on the pump, never inside a hook or a helper/UIA worker.
    sealed class Jobs {
        readonly ConcurrentQueue<Action> queue = new ConcurrentQueue<Action>();
        readonly Func<bool> signal;
        int posted;
        public Jobs(Func<bool> signal) { this.signal=signal; }
        public void Post(Action job) { queue.Enqueue(job); Wake(); }
        public void Wake() {
            if (Interlocked.Exchange(ref posted,1)==0 && !signal())
                Interlocked.Exchange(ref posted,0); // timer remains a fallback
        }
        public void Drain() {
            Interlocked.Exchange(ref posted,0);
            Action job;
            for (int i=0; i<32 && queue.TryDequeue(out job); i++) job();
            if (!queue.IsEmpty) Wake();
        }
    }

    sealed class WakeWindow : NativeWindow, IDisposable {
        const int Work = 0x8001;
        [DllImport("user32")] static extern bool PostMessage(IntPtr hwnd,int message,IntPtr w,IntPtr l);
        public Action Step;
        public WakeWindow() { CreateHandle(new CreateParams { Parent=new IntPtr(-3) }); } // HWND_MESSAGE
        public bool Signal() {
            IntPtr h=Handle;
            return h!=IntPtr.Zero && PostMessage(h,Work,IntPtr.Zero,IntPtr.Zero);
        }
        protected override void WndProc(ref Message m) {
            if (m.Msg==Work && Step!=null) Step();
            else base.WndProc(ref m);
        }
        public void Dispose() { Step=null; DestroyHandle(); }
    }

    // Only --field-test constructs this form. No activation requests, global
    // typing macro, clipboard, modifier simulation or generated Return.
    sealed class FieldTest : Form {
        readonly RichTextBox pad = new RichTextBox { Dock=DockStyle.Fill, DetectUrls=false };
        readonly Label result = new Label { Dock=DockStyle.Bottom, Height=130 };
        readonly Desktop desktop;
        readonly Hooks hooks;
        readonly Input input;
        readonly IClock clock;
        const string Sample = "thnik this works ";
        long start, next;
        int offset;
        bool finished;
        public bool Passed;
        public FieldTest(Desktop desktop, Hooks hooks, Input input, IClock clock) {
            this.desktop=desktop; this.hooks=hooks; this.input=input; this.clock=clock;
            Text = "Trailtype field test";
            ClientSize = new Size(680,250);
            Controls.Add(pad);
            Controls.Add(result);
            result.Text = "Loading. Keep the test field focused. Any physical key cancels.";
            pad.Text = "I ";
            pad.Select(2,0);
            Shown += delegate { pad.Focus(); };
            Deactivate += delegate { hooks.FieldCancelled=true; };
            desktop.Only = pad.Handle;
        }

        public void Step(Engine engine) {
            if (finished || IsDisposed) return;
            if (hooks.FieldCancelled || engine.Failed || clock.Now > 120000 ||
                (start != 0 && (!engine.Active || !desktop.Current(hooks.FixtureTarget)))) {
                Finish(false, engine);
                return;
            }
            if (!engine.Active || !pad.Focused || desktop.ModifiersDown()) return;
            if (start == 0) {
                hooks.FixtureTarget = engine.CurrentField;
                start = clock.Now;
                next = start + 300;
            }
            if (engine.Holding || clock.Now < next) return;
            if (offset < Sample.Length) {
                if (Desktop.Caps || !desktop.Current(hooks.FixtureTarget) ||
                    !input.TestLetter(Char.ToUpperInvariant(Sample[offset++]))) Finish(false, engine);
                next = clock.Now + 70;
            } else if (engine.Stats.Get("fix") != 0 || clock.Now - start > 30000) {
                Finish(pad.Text == "I think this works " && pad.SelectionLength == 0 &&
                       pad.SelectionStart == pad.TextLength && engine.Stats.Get("fix") == 1, engine);
            }
        }

        void Finish(bool ok, Engine engine) {
            Passed = ok;
            finished = hooks.FieldCancelled = true;
            engine.Exit();
            result.Text = (ok ? "PASS" : "FAIL / cancelled") + "   " +
                (clock.Now - start) + " ms. Close this window to exit.\r\n" + engine.Stats.Report();
        }
    }

    static class Program {
        [DllImport("kernel32")] static extern bool AttachConsole(int pid);
        [STAThread]
        static int Main(string[] args) {
            try {
                if (args.Length == 1 && args[0] == "--self-test") return Offline.Run(null, null);
                bool field = args.Length == 1 && args[0] == "--field-test";
                var options = new Options();
                if (!field) foreach (string arg in args) {
                    if (arg == "--shadow") options.Shadow = true;
                    else if (arg == "--undo=right-ctrl") options.UndoKey = Vks.RControl;
                    else if (arg == "--undo=right-alt") options.UndoKey = Vks.RMenu;
                    else return 64; // a typo must never start live mode
                }
                bool created;
                using (var single = new Mutex(true, @"Local\Cogwal.Trailtype.Live", out created)) {
                    if (!created) return 3;
                    return Run(options, field);
                }
            } catch (Exception) { return 1; }
        }

        static int Run(Options options, bool field) {
            Application.SetUnhandledExceptionMode(UnhandledExceptionMode.ThrowException);
            Application.EnableVisualStyles();
            var clock = new Clock();
            var desktop = new Desktop();
            var input = new Input();
            bool aborted = false;
            using (var window = new WakeWindow())
            using (var hooks = new Hooks(desktop))
            using (var timer = new System.Windows.Forms.Timer { Interval=5 }) {
                var jobs = new Jobs(window.Signal);
                var screen = new Screen(desktop, jobs.Post);
                var pipe = new Supervisor(clock,jobs.Post,options.Shadow,reply=>new LiveBrain(reply));
                var engine = new Engine(options,clock,desktop,screen,input,pipe,hooks);
                engine.Wake += jobs.Wake;
                var test = field ? new FieldTest(desktop, hooks, input, clock) : null;
                using (pipe) {
                    try {
                        hooks.Start(engine);
                        window.Step = delegate {
                            jobs.Drain();
                            pipe.Tick(engine);
                            engine.Tick();
                            if (test != null) test.Step(engine);
                            else if (!engine.Holding && (engine.ExitRequested || engine.Failed)) {
                                aborted = !engine.ExitRequested;
                                Application.ExitThread();
                            }
                            if (engine.ExitRequested && !engine.Holding) {
                                timer.Stop();
                                window.Step=null;
                                hooks.Dispose();
                                pipe.Dispose();
                            }
                        };
                        timer.Tick += delegate { if (window.Step != null) window.Step(); };
                        pipe.Tick(engine);
                        timer.Start();
                        if (test != null) Application.Run(test);
                        else Application.Run();
                    } finally {
                        timer.Stop();
                        engine.Exit();
                        hooks.Dispose();
                    }
                }
                if (AttachConsole(-1)) {
                    using (var output = new StreamWriter(Console.OpenStandardOutput()))
                        output.WriteLine(engine.Stats.Report());
                }
                return test == null ? (aborted ? 1 : 0) : (test.Passed ? 0 : 1);
            }
        }
    }
}
