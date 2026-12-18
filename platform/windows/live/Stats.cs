using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace Trailtype.Live {
    // Counters and timings only. Never put typed text in a name.
    sealed class Stats {
        readonly Dictionary<string, int> counts = new Dictionary<string, int>();
        readonly Dictionary<string, List<double>> times = new Dictionary<string, List<double>>();

        public void Count(string what) {
            lock (counts) { int n; counts.TryGetValue(what, out n); counts[what] = n + 1; }
        }
        public int Get(string what) {
            lock (counts) { int n; counts.TryGetValue(what, out n); return n; }
        }
        public void Time(string what, double ms) {
            lock (times) {
                List<double> l;
                if (!times.TryGetValue(what, out l)) times[what] = l = new List<double>();
                if (l.Count < 10000) l.Add(ms);
            }
        }
        public string Report() {
            var s = new StringBuilder();
            lock (times) foreach (var t in times.OrderBy(t => t.Key)) {
                var v = t.Value.OrderBy(x => x).ToList();
                s.AppendFormat("{0,-42} n={1,-6} median {2,7:0.00} ms  p95 {3,7:0.00}  max {4,7:0.00}\n",
                    t.Key, v.Count, v[v.Count / 2], v[Math.Min(v.Count - 1, v.Count * 95 / 100)], v[v.Count - 1]);
            }
            lock (counts) foreach (var c in counts.OrderBy(c => c.Key)) s.AppendFormat("{0,-42} {1}\n", c.Key, c.Value);
            return s.ToString();
        }
    }
}
