using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;

namespace Trailtype.Live {
    // Self-test uses the live state machine and pipe, but none of the desktop
    // adapters. Only fixed fixtures ever reach the model in this mode.
    sealed class MemoryField : IScreen, IFocus, ISender, IHelper, IClock, IHook {
        public readonly Target Field = new Target { Pause=30 };
        public readonly List<string> Lines = new List<string>();
        public readonly List<KeyEvent> Replayed = new List<KeyEvent>();
        public readonly List<KeyEvent> Delivered = new List<KeyEvent>();
        public readonly Engine Engine;
        public Action DuringSend { get; set; }
        public Action BeforeReplay { get; set; }
        public string Text = "";
        public int Caret, Edits, Reads;
        public bool Present=true, Eligible=true, Readable=true, Healthy=true;
        public bool Selection { get; set; }
        public bool Modifiers { get; set; }
        public bool Refuse { get; set; }
        public bool Hang { get; set; }
        public bool DelayReplay { get; set; }
        public int? FirstInsertion { get; set; }
        public int Limit = Int32.MaxValue;
        readonly Queue<KeyEvent> submitted = new Queue<KeyEvent>();
        public long Now { get; set; }
        Action complete;
        public MemoryField(Options options = null, IHelper helper = null) {
            Engine = new Engine(options ?? new Options(), this, this, this, this, helper ?? this, this);
        }
        public void Start() { Engine.Reply("ready"); Step(41); }
        public void Step(int ms=1) {
            Now += ms;
            Engine.Tick();
            if (complete != null && !Hang) {
                Action a = complete;
                complete = null;
                a();
            }
            Engine.Tick();
        }
        public bool Renew() { bool ok=Healthy; Healthy=true; return ok; }
        public bool Current(Target t) { return Present && t == Field; }
        public Target Capture() { return Present ? Field : null; }
        public bool ModifiersDown() { return Modifiers; }
        public void Send(int gen, string line) { Lines.Add(line); }
        public bool Request(Target expected, int count, Action<Target,ScreenText> done) {
            if (complete != null) return false;
            complete = delegate {
                if (!Present || !Eligible) { done(null,null); return; }
                Reads++;
                int start = Math.Max(0, Caret-count);
                done(Field, Readable ? new ScreenText {
                    Before=Text.Substring(start, Caret-start), FromStart=start == 0, Selection=Selection
                } : null);
            };
            return true;
        }

        public bool Type(IList<Stroke> keys) {
            Edits++;
            if (Refuse) return false;
            if (DuringSend != null) DuringSend();
            foreach (var k in keys) {
                if (Engine.AcceptEdit(true)) {
                    if (k.Vk == Vks.Left) Caret--;
                    else if (k.Vk == Vks.Right) Caret++;
                    else if (k.Vk == Vks.Back) Text = Text.Remove(--Caret,1);
                    else Text = Text.Insert(Caret++, k.Char.ToString());
                }
                Engine.AcceptEdit(false);
            }
            return true;
        }
        public int Replay(IList<KeyEvent> keys) {
            if (BeforeReplay != null) BeforeReplay();
            int n = Math.Min(FirstInsertion ?? Limit, keys.Count);
            FirstInsertion = null;
            for (int i=0; i<n; i++) submitted.Enqueue(keys[i]);
            if (!DelayReplay) DeliverReplay();
            return n;
        }
        public void DeliverReplay(int count=Int32.MaxValue) {
            while (submitted.Count != 0 && count-- > 0) {
                var k = submitted.Dequeue();
                if (Engine.AcceptReplay(k.Vk,k.Down)) { Replayed.Add(k); Deliver(k); }
            }
        }
        public bool Key(KeyEvent k) {
            if (Engine.Key(k)) return true;
            Deliver(k);
            return false;
        }
        public bool Press(int vk, bool down=true) { return Key(new KeyEvent { Vk=vk, Down=down }); }
        char accent;
        void Deliver(KeyEvent k) {
            Delivered.Add(k);
            if (!k.Down || Vks.IsModifier(k.Vk)) return;
            if (k.Vk == Vks.Back) { if (Caret > 0) Text=Text.Remove(--Caret,1); return; }
            bool dead;
            char c = UsIntl.Key(k.Vk, k.Shift, k.AltGr, k.Caps, out dead);
            if (k.Vk == Vks.Return) c='\n';
            if (dead) { accent=c; return; }
            if (c == 0) return;
            string s = accent == 0 ? c.ToString() : UsIntl.Compose(accent,c);
            accent = '\0';
            Text = Text.Insert(Caret,s);
            Caret += s.Length;
        }
        public void TypeText(string text) {
            foreach (char c in text) {
                int vk = c == '.' ? 0xBE : c == '_' ? 0xBD : Char.ToUpperInvariant(c);
                Key(new KeyEvent { Vk=vk, Down=true, Shift=Char.IsUpper(c) || c == '_' });
                Press(vk,false);
            }
        }
        public void Undo(int vk=Vks.RMenu) {
            for (int i=0; i<2; i++) { Press(vk); Press(vk,false); }
            Step(35); Step(21);
        }
    }

    static class Offline {
        public static int Run(string home, string exe) {
            try {
                var jobs = new ConcurrentQueue<Action>();
                var timer = Stopwatch.StartNew();
                bool fence = false;
                int proposals = 0;
                Action<string> disconnect = null;
                using (var pipe = new Supervisor(new Clock(),jobs.Enqueue,false,delegate(Action<string> reply) {
                    disconnect=reply;
                    return new LiveBrain(delegate(string line) {
                        jobs.Enqueue(delegate {
                            if (line == "D\t0") fence = true;
                            if (line.StartsWith("S\t",StringComparison.Ordinal)) proposals++;
                        });
                        reply(line);
                    },home,exe);
                })) {
                    var f = new MemoryField(null, pipe);
                    Func<Func<bool>,int,bool> until = delegate(Func<bool> condition, int timeout) {
                        long end = timer.ElapsedMilliseconds + timeout;
                        while (timer.ElapsedMilliseconds < end) {
                            Action job;
                            while (jobs.TryDequeue(out job)) job();
                            pipe.Tick(f.Engine);
                            f.Step(5);
                            if (f.Engine.Failed) return false;
                            if (condition()) return true;
                            Thread.Sleep(5);
                        }
                        return false;
                    };
                    if (!until(() => f.Engine.Active, 90000)) return 41;
                    f.TypeText("I thnik this works ");
                    if (!until(() => f.Engine.Stats.Get("fix") == 1, 90000) ||
                        f.Text != "I think this works " || f.Caret != f.Text.Length) return 42;
                    f.Undo();
                    if (f.Text != "I thnik this works " || f.Engine.Stats.Get("undo") != 1) return 43;
                    if (!f.Press(Vks.Return) || !until(() => !f.Engine.Holding, 1500)) return 44;
                    // Report a disconnect through the production callback.
                    // The replacement process starts with no vetoes of its own.
                    if (exe != null) {
                        disconnect("failed");
                        if (!until(() => f.Engine.Active && f.Engine.Stats.Get("helper lost")==1,90000)) return 48;
                        Console.WriteLine("PASS helper replacement after simulated disconnect");
                    }
                    f.TypeText("I still need tot ype quite nicely ");
                    if (!until(() => f.Engine.Stats.Get("fix") == 2, 90000) ||
                        !f.Text.EndsWith("\nI still need to type quite nicely ", StringComparison.Ordinal)) return 45;
                    f.Press(Vks.Return);
                    if (!until(() => !f.Engine.Holding,1500)) return 46;
                    f.TypeText("I thnik this works ");
                    // A barrier on the actual pipe, after the second occurrence.
                    // Engine generations are opaque. Use a generation-zero ping
                    // flush as a fence, with no editable ids in that context.
                    pipe.Send(0, "F\t0");
                    if (!until(() => fence,90000) || proposals != 2 || f.Edits != 3 ||
                        !f.Text.EndsWith("I thnik this works ", StringComparison.Ordinal)) return 47;
                    Console.WriteLine("PASS helper, span, caret, undo, Return and veto ({0} ms)", timer.ElapsedMilliseconds);
                }
                return 0;
            } catch (Exception) { return 49; }
        }
    }
}
