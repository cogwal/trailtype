using System;
using System.Collections.Generic;

namespace Trailtype.Live {
    sealed class Options {
        public bool Shadow;
        public int UndoKey = Vks.RMenu;
    }

    // One owner (the hook message pump). No worker can take a lock away from
    // input. Tick and completions run BETWEEN callbacks, never wait on a
    // provider, and make all transitions conditional on the original request.
    sealed class Engine {
        const int ReturnLimit = 110;
        enum Phase { Idle, Flush, Checking, Sending, ReadingBack, Releasing, Replaying }
        sealed class Fix {
            public int First, Last;
            public string Before, After;
            public bool Undo;
            public Fix Reverse(int first, int last) {
                return new Fix { First=first, Last=last, Before=After, After=Before, Undo=true };
            }
        }

        public readonly Stats Stats = new Stats();
        readonly Options options;
        readonly IClock clock;
        readonly IFocus focus;
        readonly IScreen screen;
        readonly ISender sender;
        readonly IHelper helper;
        readonly IHook hook;
        readonly TextBuffer buffer = new TextBuffer();
        readonly Queue<Fix> pending = new Queue<Fix>();
        readonly HashSet<string> veto = new HashSet<string>();
        readonly List<string> learned = new List<string>();
        readonly LinkedList<ReplayEvent> held = new LinkedList<ReplayEvent>();
        readonly LinkedList<ReplayEvent> replay = new LinkedList<ReplayEvent>();
        long ackUntil, refusedUntil;
        int refusals;
        public event Action Wake;
        Phase phase;
        Target target, owner;
        int generation, epoch, ownerEpoch, request, acknowledgements;
        long lastKey, lastTap, tapStart, discoverAt, renewAt, started, deadline, readUntil, nextRead;
        bool discover, reading, tapped, tapDown, done, flushing, releasing, undoRequested;
        bool deferred, disabled, failed, ready;
        char accent;
        Fix undo, edit;
        string expected;
        public bool ExitRequested { get; private set; }
        public bool Active { get { return ready && !disabled && !failed && target != null; } }
        public bool Holding { get { return owner != null; } }
        public int HoldId { get; private set; }
        public bool Enabled { get { return ready && !disabled && !failed; } }
        public bool Failed { get { return failed; } }
        public Target CurrentField { get { return target; } }
        public bool Ready { get { return ready; } }

        public Engine(Options options, IClock clock, IFocus focus, IScreen screen,
                      ISender sender, IHelper helper, IHook hook) {
            this.options = options;
            this.clock = clock;
            this.focus = focus;
            this.screen = screen;
            this.sender = sender;
            this.helper = helper;
            this.hook = hook;
            renewAt = clock.Now + 5000;
        }

        void Send(string command) { helper.Send(generation, command + "\t" + generation); }

        void Reset(bool boundary) {
            ++request;
            reading = false;
            phase = Holding ? Phase.Releasing : Phase.Idle;
            if (Holding && !releasing && Wake != null) Wake();
            undo = edit = null;
            pending.Clear();
            accent = '\0';
            tapped = tapDown = deferred = undoRequested = false;
            buffer.Reset(boundary);
            ++generation;
            if (ready && !failed) Send("R");
        }

        public void FocusChanged() {
            ++epoch;
            Rescan();
        }

        // Navigation invalidates the text, but does not itself prove a
        // focus change. A later real Return in the same batch still belongs
        // to the user. The foreground/epoch checks run on every replay.
        void Rescan() {
            target = null;
            Reset(false);
            discover = Enabled;
            discoverAt = clock.Now + 40;
        }

        // Caret events are also raised for normal typing and our own keys.
        // An unexplained move invalidates even a suffix that looks identical.
        public void CaretChanged() {
            if (Active && phase != Phase.Sending && phase != Phase.ReadingBack &&
                clock.Now - lastKey > 120) FocusChanged();
        }

        public void Toggle() {
            disabled = !disabled;
            Stats.Count(disabled ? "off" : "on");
            // Disabling does not, by itself, cancel a real Return.
            target = null;
            Reset(false);
            discover = Enabled;
            discoverAt = clock.Now + 40;
        }

        public void Fail() {
            failed = true;
            target = null;
            discover = false;
            Reset(false);
            Stats.Count("disabled after failure");
        }

        public void HelperLost() {
            ready = false;
            Stats.Count("helper lost");
            Rescan(); // lose context, not the physical Return's focus epoch
        }

        public void RequestExit() {
            ExitRequested = true;
            Fail();
        }

        public void Exit() {
            RequestExit();
            // Previously submitted input is already in the OS queue. Drain
            // only the subsequent physical keys, never repeat a submission.
            Release();
        }

        void Discover() {
            int id = ++request;
            long start = clock.Now;
            if (!screen.Request(null, 400, delegate(Target found, ScreenText s) {
                if (id != request || !Enabled) return;
                reading = false;
                Stats.Time("focus and seed", clock.Now - start);
                if (clock.Now > readUntil || found == null || s == null || !focus.Current(found)) return;
                target = found;
                // Screen text is read-only history, never given editable ids.
                bool usable = !s.Selection;
                string prefix = usable ? s.Before : "";
                Reset(usable && (prefix.Length == 0 ? s.FromStart : Char.IsWhiteSpace(prefix[prefix.Length-1])));
                if (usable) Seed(prefix);
            })) return;
            readUntil = start + 500;
            discover = false;
            reading = true;
        }

        void Seed(string prefix) {
            if (prefix.Length > 400) {
                int i = prefix.Length - 400;
                while (i < prefix.Length && !Char.IsWhiteSpace(prefix[i])) i++;
                prefix = prefix.Substring(i);
            }
            if (prefix.Length == 0) return;
            var flat = prefix.ToCharArray();
            for (int i=0; i<flat.Length; i++)
                if (Char.IsControl(flat[i]) || Char.IsWhiteSpace(flat[i])) flat[i] = ' ';
            helper.Send(generation, "C\t" + generation + "\t" + new string(flat));
        }

        void Push(TextBuffer.Token token) {
            if (token != null)
                helper.Send(generation, "P\t" + generation + "\t" + token.Id + "\t" + token.Text);
        }

        // Called only for physical input (and foreign injected keys). No
        // provider, file, model, SendInput, waits or window messages here.
        public bool Key(KeyEvent key) {
            long pressed = clock.Now;
            long stamp = key.Down && key.Vk == Vks.Return ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            // Never manufacture a Return on behalf of another injector.
            if (key.Injected && key.Vk == Vks.Return) {
                if (Active) Rescan();
                return false;
            }
            if (Holding) {
                if (ownerEpoch == epoch && !focus.Current(owner)) FocusChanged();
                Hold(key, pressed);
                if (phase == Phase.Replaying) phase = Phase.Releasing;
                if (phase == Phase.Releasing) {
                    if (Wake != null) Wake();
                } else if (clock.Now >= deadline || held.Count >= 256) {
                    Stats.Count("hold limit");
                    Reset(false);
                }
                return true;
            }
            if (!Active) {
                // A key during discovery may already be included in the seed.
                // Discard the stale read and wait for quiet before trying again.
                if (reading && key.Down) FocusChanged();
                return false;
            }
            if (!focus.Current(target)) { FocusChanged(); return false; }
            if (key.Down && phase == Phase.Checking) {
                // Normal preflight never blocks typing. Re-locate the same
                // stable ids after the new input has reached the field.
                ++request;
                reading = false;
                phase = Phase.Idle;
            }
            if (key.Down && key.Vk == Vks.Return && !key.Injected && !key.Ctrl &&
                !key.Alt && !key.Win && accent == 0 && !options.Shadow) {
                Push(buffer.EndLine());
                if (buffer.Tokens.Count != 0) {
                    BeginHold(true, pressed);
                    Hold(key, pressed);
                    phase = Phase.Flush;
                    helper.Send(generation, "F\t" + generation + "\t" + stamp);
                    return true;
                }
            }
            Observe(key);
            return false;
        }

        void Observe(KeyEvent key) {
            if (key.Injected) { if (key.Down) Rescan(); return; }
            if (key.Vk == options.UndoKey) {
                if (key.Down && !tapDown) {
                    tapDown = true;
                    tapStart = clock.Now;
                } else if (!key.Down && tapDown) {
                    tapDown = false;
                    if (clock.Now - tapStart > 350) tapped = false;
                    else if (tapped && tapStart - lastTap <= 350) {
                        tapped = false;
                        undoRequested = undo != null && accent == 0 && !options.Shadow;
                    } else { tapped = true; lastTap = tapStart; }
                }
                return;
            }
            // AltGr is bracketed by a synthetic left Control.
            if (key.Vk != Vks.LControl) tapped = tapDown = false;
            if (Vks.IsModifier(key.Vk) || !key.Down) return;
            lastKey = clock.Now;
            if (key.Win || ((key.Ctrl || key.Alt) && !key.AltGr)) { Rescan(); return; }
            if (key.Vk == Vks.Return) {
                if (options.Shadow && accent == 0) {
                    Push(buffer.EndLine());
                    if (buffer.Tokens.Count != 0) Send("F");
                }
                Reset(true);
                return;
            }
            if (key.Vk == Vks.Back) {
                int id;
                bool reopen;
                if (accent != 0 || !buffer.Backspace(out id, out reopen)) { Rescan(); return; }
                if (id != 0) helper.Send(generation, "K\t" + generation + "\t" + id);
                if (reopen) Send("O");
                return;
            }
            bool dead;
            char c = UsIntl.Key(key.Vk, key.Shift, key.AltGr, key.Caps, out dead);
            if (c == 0 || (dead && accent != 0)) { Rescan(); return; }
            if (dead) { accent = c; return; }
            string text = accent == 0 ? c.ToString() : UsIntl.Compose(accent, c);
            accent = '\0';
            if (buffer.Length >= 2048) Reset(false);
            bool space;
            foreach (var t in buffer.Type(text, out space)) Push(t);
            if (space) { deferred = false; Send("B"); }
        }

        static string Pair(string a, string b) {
            return (a + "\t" + b).Replace('\u2019', '\'').ToLowerInvariant();
        }

        public void Reply(string line) {
            if (failed) return;
            if (line == "failed") { HelperLost(); return; }
            if (line == "ready") {
                foreach (string command in learned) helper.Send(0, command);
                ready = true;
                Rescan();
                return;
            }
            if (!ready) return;
            string[] f = line.Split('\t');
            int first, last;
            if (options.Shadow && f.Length == 7 && f[0] == "S") {
                Stats.Count("shadow proposals");
                return;
            }
            if (!Active || f.Length < 2 || f[1] != generation.ToString()) return;
            // Only proposals that preceded D may enter the edit queue.
            if (flushing && (done || clock.Now >= deadline)) return;
            if (f[0] == "D" && phase == Phase.Flush) { done = true; return; }
            if (f.Length != 7 || f[0] != "S" || !Int32.TryParse(f[2], out first) ||
                !Int32.TryParse(f[3], out last) || buffer.IndexOf(first) < 0 ||
                buffer.IndexOf(last) < 0 || veto.Contains(Pair(f[4], f[5]))) return;
            pending.Enqueue(new Fix { First=first, Last=last, Before=f[4], After=f[5] });
        }

        void BeginHold(bool flush, long start) {
            ++HoldId;
            owner = target;
            ownerEpoch = epoch;
            flushing = flush;
            done = false;
            started = start;
            deadline = started + (flush ? ReturnLimit : 250);
        }

        bool CanStart() { return !flushing || clock.Now < deadline; }

        void Check() {
            edit = undoRequested ? undo : pending.Peek();
            int a = buffer.IndexOf(edit.First), b = buffer.IndexOf(edit.Last);
            if (a < 0 || b < a || buffer.Span(a,b) != edit.Before ||
                !buffer.IsStandalone(a,b) || edit.After.Trim().Length == 0 ||
                edit.Before == edit.After || edit.After.Length > 96) {
                Reset(false);
                return;
            }
            string suffix = buffer.From(buffer.Tokens[b].End);
            expected = buffer.From(buffer.Tokens[a].Start);
            if (suffix.Length > 60 && !edit.Undo && !flushing) {
                // A late answer about a word the user has long left behind.
                // Nothing is wrong with the context: skip only this fix.
                pending.Dequeue();
                Stats.Count("out of reach");
                return;
            }
            if (suffix.Length > 60 || expected.Length > 156 ||
                !TextBuffer.KeySafe(expected) || !TextBuffer.KeySafe(edit.After)) {
                Reset(false);
                return;
            }
            phase = Phase.Checking;
            Read(false);
        }

        void Read(bool after) {
            int id = ++request;
            long start = clock.Now;
            readUntil = start + (after ? 80 : 90);
            reading = screen.Request(target, expected.Length + 1, delegate(Target found, ScreenText s) {
                if (id != request) return;
                reading = false;
                Stats.Time(after ? "read back" : "preflight", clock.Now - start);
                if (found != target || !Active || !focus.Current(target)) { FocusChanged(); return; }
                if (clock.Now >= readUntil || (Holding && clock.Now >= deadline)) { Reset(false); return; }
                if (s == null && !after && !flushing && !edit.Undo &&
                    !buffer.Text.EndsWith(" ", StringComparison.Ordinal)) {
                    deferred = true;
                    phase = Phase.Idle;
                    return;
                }
                if (!Matches(s)) {
                    Stats.Count(after ? "unconfirmed edit" : "check failed");
                    Reset(false);
                    return;
                }
                if (after) Confirm();
                else Commit();
            });
            if (!reading) Reset(false);
        }

        bool Matches(ScreenText s) {
            if (s == null || s.Selection || !s.Before.EndsWith(expected, StringComparison.Ordinal)) return false;
            int start = s.Before.Length - expected.Length;
            return start == 0 ? s.FromStart : !TextBuffer.IsWordChar(s.Before[start-1]);
        }

        void Commit() {
            if (!CanStart() || focus.ModifiersDown() || accent != 0) { Reset(false); return; }
            // Detect silent hook removal before committing even if the periodic
            // health check hasn't run yet. No probe keystrokes.
            if (!Renew() || !Active || !focus.Current(target)) { FocusChanged(); return; }
            if (!CanStart()) { Reset(false); return; }
            string tail = expected.Substring(edit.Before.Length);
            var strokes = TextBuffer.Strokes(edit.Before, edit.After, tail.Length);
            expected = edit.After + tail;
            if (!Holding) BeginHold(false, clock.Now);
            phase = Phase.Sending;
            acknowledgements = strokes.Count * 2;
            if (!sender.Type(strokes)) Fail();  // never retry an uncertain edit
        }

        // Check each tagged down again, including if focus changed in SendInput.
        // Always allow releases. A rejected down invalidates the entire batch.
        public bool AcceptEdit(bool down) {
            if (phase != Phase.Sending || acknowledgements == 0 || !Active ||
                epoch != ownerEpoch || clock.Now >= deadline || !focus.Current(owner)) {
                if (phase == Phase.Sending) FocusChanged();
                return !down;
            }
            if (--acknowledgements == 0) {
                phase = Phase.ReadingBack;
                nextRead = clock.Now + (flushing ? 10 : 20);
            }
            return true;
        }

        void Confirm() {
            int a = buffer.IndexOf(edit.First), b = buffer.IndexOf(edit.Last);
            int first, last;
            buffer.Replace(a, b, edit.After, out first, out last);
            if (edit.Undo) {
                string command = "U\t" + edit.After + "\t" + edit.Before;
                if (veto.Add(Pair(edit.After, edit.Before))) learned.Add(command);
                helper.Send(0, command);
                ++generation;
                Send("R");
                Seed(buffer.FinishedContext);
                undo = null;
                undoRequested = false;
                pending.Clear();
                Stats.Count("undo");
            } else {
                pending.Dequeue();
                undo = edit.Reverse(first, last);
                Stats.Count("fix");
            }
            lastKey = clock.Now;
            phase = flushing && pending.Count > 0 && CanStart() ? Phase.Flush : Phase.Releasing;
        }

        bool SameOwner { get { return ownerEpoch == epoch && focus.Current(owner); } }

        void Hold(KeyEvent key, long pressed) {
            bool enter = key.Down && key.Vk == Vks.Return;
            if (enter) deadline = Math.Min(deadline, pressed + ReturnLimit);
            // A new Return can belong to a different field during a drain.
            // Do not observe any of that field's text under the old identity.
            held.AddLast(new ReplayEvent { Key=key, Epoch=epoch,
                Target=enter && ownerEpoch != epoch ? focus.Capture() : owner });
        }

        // Replay in a single insertion. A callback can be reentrant, so detach
        // the batch first. Never construct a Return from anything but a held
        // physical down. Recheck identity again when Windows delivers it.
        sealed class ReplayEvent {
            public KeyEvent Key;
            public Target Target;
            public int Epoch;
        }
        void Released() {
            if (held.Count != 0) {
                phase = Phase.Releasing;
                if (refusedUntil == 0 && Wake != null) Wake();
            } else if (replay.Count != 0) phase = Phase.Replaying;
            else {
                owner = null;
                phase = Phase.Idle;
                ackUntil = refusedUntil = 0;
                refusals = 0;
            }
        }

        void Release() {
            if (!Holding || releasing) return;
            releasing = true;
            try {
                if (flushing) Reset(true);
                if (ackUntil == 0) Stats.Time(flushing ? "Return hold" : "edit hold", clock.Now - started);
                flushing = false;
                // Stage acknowledgements before SendInput (it may reenter).
                // Unaccepted events go BEFORE any arrivals during the call.
                // Bound each pass so the hook pump can service other messages.
                for (int attempt=0; attempt<4 && held.Count != 0; attempt++) {
                    var batch = new List<KeyEvent>(Math.Min(256,held.Count));
                    while (held.Count != 0 && batch.Count < 256) {
                        var item = held.First.Value;
                        held.RemoveFirst();
                        if (item.Key.Down && item.Key.Vk == Vks.Return &&
                            (item.Epoch != epoch || !focus.Current(item.Target))) continue;
                        batch.Add(item.Key);
                        replay.AddLast(item);
                    }
                    if (batch.Count == 0) break;
                    int sent = sender.Replay(batch);
                    for (int i=sent; i<batch.Count; i++) {
                        held.AddFirst(replay.Last.Value);
                        replay.RemoveLast();
                    }
                    if (sent == 0) {
                        if (refusedUntil == 0) refusedUntil = clock.Now + 250;
                        if (++refusals >= 4 && clock.Now >= refusedUntil) {
                            Stats.Count("Windows refused replay");
                            held.Clear();
                            Fail();
                        }
                        break;
                    }
                    if (replay.Count != 0 && ackUntil == 0) ackUntil = clock.Now + 2000;
                    refusedUntil = 0;
                    refusals = 0;
                    if (sent != batch.Count) Stats.Count("partial replay");
                }
                Released();
            } finally { releasing = false; }
        }

        public bool AcceptReplay(int vk, bool down) {
            if (replay.Count == 0) return !down;
            ReplayEvent item = replay.First.Value;
            var key = item.Key;
            // Some layouts synthesize extra Control edges around AltGr.
            // Never let one consume the next physical event's acknowledgement.
            if (key.Vk != vk || key.Down != down) return !down || (vk != Vks.LControl && vk != Vks.Return);
            replay.RemoveFirst();
            ackUntil = replay.Count == 0 ? 0 : clock.Now + 2000;
            if (replay.Count == 0 && !releasing) Released();
            bool same = item.Epoch == epoch && focus.Current(item.Target);
            if (key.Down && key.Vk == Vks.Return && !same) return false;
            if (same && Active && target == item.Target) Observe(key);
            return true;
        }

        bool Renew() {
            renewAt = clock.Now + 5000;
            if (hook.Renew()) return true;
            Stats.Count("hook lost");
            FocusChanged();
            return false;
        }

        public void Tick() {
            long now = clock.Now;
            if (Holding && ownerEpoch == epoch && !SameOwner) FocusChanged();
            if (Holding && phase != Phase.Replaying && phase != Phase.Releasing && now >= deadline) {
                Stats.Count("hold limit");
                Reset(false);
            }
            if (phase == Phase.Replaying && replay.Count != 0 && now >= ackUntil) {
                // Accepted events already belong to Windows. Never retry
                // those, even if the hook disappeared. This phase is reached
                // only once the entire physical queue has been submitted.
                Fail();
                owner = null;
                phase = Phase.Idle;
            }
            if (reading && now >= readUntil) {
                Stats.Count("read timeout");
                Reset(false);
            }
            if (phase == Phase.Releasing) { Release(); return; }
            if (phase == Phase.Replaying) return;
            if (!Holding && now >= renewAt) Renew();
            if (!Enabled) return;
            if (discover && !reading && now >= discoverAt && !Holding) Discover();
            if (!Active) return;
            if (flushing && (phase == Phase.Flush || phase == Phase.Checking) && !CanStart()) {
                Stats.Count("flush timeout");
                Release();
                return;
            }
            if (reading) return;
            if (phase == Phase.ReadingBack && now >= nextRead) { Read(true); return; }
            if (phase == Phase.Flush) {
                if (!done) return;
                if (!undoRequested && pending.Count == 0) { Release(); return; }
                if (now < started + 30) return;
            } else if (phase != Phase.Idle || deferred || accent != 0 ||
                       (!undoRequested && pending.Count == 0) ||
                       now - lastKey < (undoRequested ? 30 : target.Pause)) return;
            if (!focus.Current(target)) { FocusChanged(); return; }
            if (!focus.ModifiersDown()) Check();
        }
    }
}
