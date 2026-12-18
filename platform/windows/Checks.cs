using System;
using System.Collections.Concurrent;

namespace Trailtype {
    // The setup pipeline uses only this hard-coded synthetic fixture. No hooks,
    // simulation of system input, clipboard, or access to other windows.
    static class Checks {
        public static int Run() {
            try {
                var demo = new Draft(delegate { });
                demo.Update("🖊 Iwould go  now ",false);
                var fix = demo.Accept("🖊 Iwould go  now ", "S\t1\t2\t2\tIwould\tI would\t1");
                if (fix == null || fix.Start != 3) return 11;
                if (demo.Accept("🖊 I would go  now ", "S\t1\t3\t4\tgo now\tgone\t1") != null) return 12;
                fix = demo.Accept("🖊 I would go  now ", "S\t1\t4\t4\tnow\tnew\t1");
                if (fix == null || fix.Start != 15) return 13;
                demo.Update("I changed the draft",true);
                if (demo.Accept("I changed the draft", "S\t1\t1\t1\tI\tx\t1") != null) return 14;

                var queue = new BlockingCollection<string>();
                using (var engine = new Brain(queue.Add)) {
                    string line;
                    if (!queue.TryTake(out line,90000) || line != "ready") return 20;
                    var draft = new Draft(engine.Send);
                    string text = "I thnik this works";
                    draft.Update(text,true);
                    if (!queue.TryTake(out line,90000)) return 21;
                    fix = draft.Accept(text,line);
                    if (fix == null || fix.Start != 2 || fix.Before != "thnik" || fix.After != "think") return 22;
                    if (!queue.TryTake(out line,30000) || line != "D\t1") return 23;
                    draft.Reject(fix);
                    draft.Update(text,true);
                    if (!queue.TryTake(out line,90000) || line != "D\t2") return 24;
                }
                return 0;
            } catch (Exception) { return 30; }
        }
    }
}
