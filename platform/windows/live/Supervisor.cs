using System;
using System.Collections.Generic;
using System.Threading;

namespace Trailtype.Live {
    interface IChild : IHelper, IDisposable {
        bool Stalled { get; }
    }

    // Both Process.Start and Brain.Dispose (which can wait then kill a
    // wedged child) run outside the hook pump. Let this thread finish cleanup
    // on normal exit. The pump only ever signals it.
    sealed class LiveBrain : IChild {
        readonly ManualResetEventSlim stop = new ManualResetEventSlim();
        volatile Brain brain;
        public LiveBrain(Action<string> reply, string home=null, string exe=null) {
            var worker = new Thread(delegate() {
                var started = new ManualResetEventSlim();
                try {
                    try {
                        brain = new Brain(delegate(string line) {
                            // Serve may complete its handshake before the
                            // constructor returns. Publish the pipe first.
                            if (line == "ready") started.Wait();
                            if (!stop.IsSet) reply(line);
                        // Leave 15 ms of the 110 ms hold for delivery and editing.
                        // --line-fix: whole-line proposals in idle moments.
                        }, home, exe, "--return-ms 95 --line-fix");
                    } finally { started.Set(); }
                    stop.Wait();
                    brain.Dispose();
                } catch (Exception) {
                    if (!stop.IsSet) reply("failed");
                }
            }) { Name="Trailtype helper lifetime" };
            worker.Start();
        }
        public bool Stalled { get { return brain != null && brain.Stalled; } }
        public void Send(int gen, string line) { brain.Send(gen,line); }
        public void Dispose() { stop.Set(); }
    }

    // Owned by the pump. Each attempt gets a separate callback identity:
    // EOF, Exited, late proposals and late handshakes can race one another.
    sealed class Supervisor : IHelper, IDisposable {
        readonly IClock clock;
        readonly Action<Action> post;
        readonly Func<Action<string>,IChild> launch;
        readonly Queue<long> starts = new Queue<long>();
        readonly bool shadow;
        IChild child;
        int attempt, startupFailures;
        long retryAt, startupUntil;
        bool disposed;

        public Supervisor(IClock clock, Action<Action> post, bool shadow, Func<Action<string>,IChild> launch) {
            this.clock=clock; this.post=post; this.shadow=shadow; this.launch=launch;
        }
        public void Send(int gen, string line) {
            if (child != null) child.Send(shadow ? 0 : gen,line);
        }
        void Stop() {
            ++attempt;
            if (child != null) child.Dispose();
            child = null;
        }
        public void Dispose() { disposed=true; Stop(); }

        void Lost(Engine engine) {
            bool startupTimeout = !engine.Ready && clock.Now >= startupUntil;
            Stop();
            engine.HelperLost();
            retryAt = clock.Now + 1000;
            // Slow startup hangs can each outlive the rolling window.
            if (startupTimeout && ++startupFailures >= 3) engine.Fail();
        }
        public void Tick(Engine engine) {
            if (disposed || engine.Failed || engine.ExitRequested) return;
            long now = clock.Now;
            if (child != null) {
                if (child.Stalled || (!engine.Ready && now >= startupUntil)) Lost(engine);
                return;
            }
            if (now < retryAt) return;
            while (starts.Count != 0 && now-starts.Peek() >= 60000) starts.Dequeue();
            if (starts.Count >= 3) { engine.Fail(); return; }
            starts.Enqueue(now);
            startupUntil = now + 120000;
            int id = ++attempt;
            try {
                child = launch(line => post(delegate {
                    if (id != attempt || engine.Failed) return;
                    if (line == "failed") { Lost(engine); return; }
                    if (line == "ready") startupFailures=0;
                    engine.Reply(line);
                }));
            } catch (Exception) { Lost(engine); }
        }
    }
}
