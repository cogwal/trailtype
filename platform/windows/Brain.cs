using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;

namespace Trailtype {
    // All model work and pipe I/O stays off the editor thread. Only the child
    // process receives the draft. Never redirect output to a persistent file.
    sealed class Brain : IDisposable {
        readonly Process process = new Process();
        readonly BlockingCollection<Tuple<int,string>> pending = new BlockingCollection<Tuple<int,string>>();
        readonly Action<string> reply;
        volatile bool stopping;
        volatile int generation;
        readonly object gate = new object();
        int owed; // in-flight writes and decision pings, guarded by gate

        readonly Stopwatch uptime = Stopwatch.StartNew();
        long busySince;
        public bool Stalled {
            get {
                long since = Interlocked.Read(ref busySince);
                return since != 0 && uptime.ElapsedMilliseconds - since > 15000;
            }
        }

        // --staged: the helper answers a B or F quickly and finishes hard words
        // while the user types on. Their S lines arrive at any later moment.
        // --return-ms N gives the helper a target from the Live key-down.
        public Brain(Action<string> onReply, string home = null, string executable = null, string options = "") {
            reply = onReply;
            home = home ?? AppDomain.CurrentDomain.BaseDirectory;
            process.StartInfo = new ProcessStartInfo {
                FileName = executable ?? Path.Combine(home, "trailtype-brain.exe"),
                WorkingDirectory = home,
                Arguments = "--span --model model.ttlm --dicts dicts --llm \"" + Model() + "\" --gpu 0 --layout us-intl --staged " + options,
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardInput = true, RedirectStandardOutput = true,
                RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8
            };
            process.StartInfo.EnvironmentVariables["TT_HUNSPELL_NGRAM"] = "1";
            process.ErrorDataReceived += delegate { };
            process.EnableRaisingEvents = true;
            process.Exited += delegate { if (!stopping) reply("failed"); };
            process.Start();
            process.BeginErrorReadLine();
            new Thread(Serve) { IsBackground = true, Name = "Trailtype CPU" }.Start();
        }

        // Another GGUF file for both apps, for example a smaller Q4 one, without
        // a new build: set TRAILTYPE_MODEL to its full path. Default: llm.gguf.
        static string Model() {
            string path = Environment.GetEnvironmentVariable("TRAILTYPE_MODEL");
            return String.IsNullOrEmpty(path) || !File.Exists(path) ? "llm.gguf" : path;
        }

        public void Send(int gen, string command) {
            if (gen > 0) generation = gen;
            pending.Add(Tuple.Create(gen, command));
        }

        void Serve() {
            try {
                using (var input = new StreamWriter(process.StandardInput.BaseStream, new UTF8Encoding(false))) {
                    input.NewLine = "\n";
                    input.AutoFlush = true;
                    // With a UTF-8 console or system code page, .NET Framework has
                    // already written a BOM to this pipe. End that line first, or
                    // the helper ignores the ping and never becomes ready.
                    input.WriteLine();
                    input.WriteLine("Q");
                    if (process.StandardOutput.ReadLine() != "Q") throw new IOException();
                    reply("ready");
                    new Thread(Listen) { IsBackground = true, Name = "Trailtype replies" }.Start();
                    foreach (var item in pending.GetConsumingEnumerable()) {
                        if (stopping) break;
                        if (item.Item1 != 0 && item.Item1 != generation) continue;
                        bool decide = item.Item2.StartsWith("B\t") || item.Item2.StartsWith("F\t");
                        // Keep writing in order, even while a B is running.
                        // Its Q is a health check, never a barrier for F or R.
                        lock (gate) {
                            if (owed++ == 0) Interlocked.Exchange(ref busySince, uptime.ElapsedMilliseconds + 1);
                        }
                        input.WriteLine(item.Item2);
                        if (decide) input.WriteLine("Q");
                        else {
                            lock (gate) {
                                if (--owed == 0) Interlocked.Exchange(ref busySince, 0);
                            }
                        }
                    }
                }
            } catch (Exception) {
                if (!stopping) reply("failed");
            }
        }

        // Every line from the helper, including fixes nobody waits for.
        void Listen() {
            try {
                for (;;) {
                    string line = process.StandardOutput.ReadLine();
                    if (line == null) throw new EndOfStreamException();
                    if (line != "Q") { if (!stopping) reply(line); continue; }
                    lock (gate) {
                        Interlocked.Exchange(ref busySince, --owed == 0 ? 0 : uptime.ElapsedMilliseconds + 1);
                    }
                }
            } catch (Exception) {
                if (!stopping) reply("failed");
            }
        }

        public void Dispose() {
            stopping = true;
            pending.CompleteAdding();
            try {
                if (!process.WaitForExit(350)) process.Kill();
            } catch (InvalidOperationException) { }
            process.Dispose();
        }
    }

    sealed class Patch {
        public int Start;
        public string Before, After;
        public bool Matches(string text) {
            return Start >= 0 && Start + Before.Length <= text.Length &&
                String.CompareOrdinal(text, Start, Before, 0, Before.Length) == 0;
        }
    }

    // One id per whitespace-delimited token, as in tt-span --protocol.
    // Indexes are UTF-16 offsets into the actual draft, never Rust byte offsets.
    sealed class Draft {
        readonly Action<int,string> send;
        readonly List<int> starts = new List<int>();
        readonly List<int> ends = new List<int>();
        string sent = "";
        int gen;
        // Tokens inside a fix. A late fix can be left of an earlier one.
        readonly HashSet<int> done = new HashSet<int>();
        public Draft(Action<int,string> output) { send = output; Reset(); }
        public string Id { get { return gen.ToString(); } }
        public void Reset() {
            starts.Clear();
            ends.Clear();
            sent = "";
            done.Clear();
            send(++gen, "R\t" + gen);
        }

        public void Update(string text, bool finish) {
            // Appends do not invalidate in-flight corrections. Editing a
            // submitted token, including extending a flushed word, does.
            if (!text.StartsWith(sent, StringComparison.Ordinal) ||
                (sent.Length > 0 && text.Length > sent.Length &&
                !Char.IsWhiteSpace(sent[sent.Length-1]) && !Char.IsWhiteSpace(text[sent.Length]))) Reset();
            int pos = sent.Length;
            while (pos < text.Length) {
                if (Char.IsWhiteSpace(text[pos])) { pos++; continue; }
                int start = pos;
                while (pos < text.Length && !Char.IsWhiteSpace(text[pos])) pos++;
                if (pos == text.Length && !finish) { pos = start; break; }
                starts.Add(start);
                ends.Add(pos);
                send(gen, "P\t" + gen + "\t" + starts.Count + "\t" + text.Substring(start, pos-start));
                if (pos < text.Length) send(gen, "B\t" + gen);
            }
            sent = text.Substring(0, pos);
            if (finish) send(gen, "F\t" + gen);
        }

        public Patch Accept(string text, string line) {
            var f = line.Split('\t');
            int first, last;
            if (f.Length != 7 || f[0] != "S" || f[1] != Id ||
                !int.TryParse(f[2], out first) || !int.TryParse(f[3], out last) ||
                first < 1 || first > last || last > ends.Count ||
                !text.StartsWith(sent, StringComparison.Ordinal)) return null;
            for (int i=first; i<=last; i++) if (done.Contains(i)) return null;
            int start = starts[first-1], end = ends[last-1];
            var fix = new Patch { Start=start, Before=f[4], After=f[5] };
            // Never replace across line breaks, tabs or repeated whitespace.
            if (end-start != fix.Before.Length || !fix.Matches(text) || fix.After.Length == 0) return null;
            for (int i=first; i<=last; i++) done.Add(i);
            int delta = fix.After.Length - fix.Before.Length;
            sent = sent.Remove(start, end-start).Insert(start, fix.After);
            for (int i=last; i<starts.Count; i++) {
                starts[i] += delta;
                ends[i] += delta;
            }
            return fix;
        }

        public void Reject(Patch fix) {
            send(0, "U\t" + fix.Before + "\t" + fix.After);
            Reset();
        }
    }
}
