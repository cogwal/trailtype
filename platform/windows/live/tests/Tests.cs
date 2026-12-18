using System;
using System.Collections.Generic;
using System.Linq;

namespace Trailtype.Live {
    static class Tests {
        static int count;
        static void Assert(bool check) {
            if (!check) throw new InvalidOperationException("assertion failed");
        }
        static void Test(string name, Action body) {
            Console.Write(name + " ... ");
            body();
            count++;
            Console.WriteLine("PASS");
        }
        static MemoryField Session(string text="wrld ok ") {
            var f = new MemoryField();
            f.Start();
            f.TypeText(text);
            return f;
        }
        static void Fix(MemoryField f, int gen=2) {
            f.Engine.Reply("S\t" + gen + "\t1\t1\twrld\tworld\t1");
        }
        static void Apply(MemoryField f) { Fix(f); f.Step(31); f.Step(21); }
        static void Layout() {
            var windows = new KbdTables("kbdusx.dll");
            int checks=0;
            foreach (int vk in UsIntl.AllKeys) for (int i=0; i<8; i++) {
                bool shift=(i&1)!=0, alt=(i&2)!=0, caps=(i&4)!=0, d, w;
                char actual = UsIntl.Key(vk,shift,alt,caps,out d);
                char expected = windows.Key(vk,shift,alt,caps,out w);
                if (actual != expected || d != w)
                    throw new Exception(String.Format("table vk={0:X} flags={1} expected {2:X} actual {3:X}",vk,i,(int)expected,(int)actual));
                if (d) foreach (char c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ !")
                    Assert(UsIntl.Compose(actual,c) == windows.Compose(expected,c));
                checks++;
            }
            Console.Write(checks + " mappings ");
        }

        static void Buffer() {
            Test("kbdusx static layout and combinations", Layout);
            Test("split, merge and unfinished word preserve offsets", delegate {
                var b = new TextBuffer();
                b.Reset(true);
                bool space;
                b.Type("dasist über heu",out space);
                int tail = b.Tokens[1].Id, first,last;
                b.Replace(0,0,"das ist",out first,out last);
                Assert(b.IndexOf(tail)==2 && b.Text=="das ist über heu");
                b.Replace(0,1,"dasist",out first,out last);
                Assert(b.Type("te ",out space)[0].Start==12 && b.Text=="dasist über heute ");
            });
            Test("safe key distances and common prefix", delegate {
                Assert(!TextBuffer.KeySafe("🐈") && !TextBuffer.KeySafe("u\u0308") && !TextBuffer.KeySafe("a\n"));
                string[] words={"a","an","then","groß","größer","ab dc","gof or","go for","café","cafe"};
                foreach (string a in words) foreach (string b in words) {
                    string value=a;
                    foreach (var k in TextBuffer.Strokes(a,b,0))
                        value=k.Vk == Vks.Back ? value.Substring(0,value.Length-1) : value+k.Char;
                    Assert(value==b);
                }
                Assert(TextBuffer.Strokes("test","tests",0).Count==1);
            });
            Test("withdraw on backspace, reopen punctuation, no stale id", delegate {
                var f=Session("wrld ");
                f.Press(Vks.Back);
                Assert(f.Lines.Contains("K\t2\t1"));
                f.TypeText("x. ");
                f.Press(Vks.Back);
                Assert(f.Lines.Last()=="O\t2");
                Apply(f);
                Assert(f.Edits==0);
                f=Session("wrld. ");
                f.Press(Vks.Back); f.Press(Vks.Back);
                Assert(f.Lines.Last()=="K\t2\t1");
            });
            Test("blocked extension, identifier, repeated whitespace", delegate {
                foreach (string s in new[]{"wrld.tx","wrld.txt ","wrld_x ","wrld."}) {
                    var f=Session(s); Apply(f); Assert(f.Edits==0);
                }
                var span=Session("go  for ");
                span.Engine.Reply("S\t2\t1\t2\tgo for\tgofor\t1");
                span.Step(40); Assert(span.Edits==0);
            });
        }

        static void Edits() {
            Test("verified early fix, inverse, veto and refreshed context", delegate {
                var f=Session("wrld ok ne");
                Apply(f);
                Assert(f.Text=="world ok ne" && f.Caret==11 && f.Reads==3);
                f.Undo();
                Assert(f.Text=="wrld ok ne" && f.Caret==10);
                Assert(f.Lines.Contains("U\twrld\tworld") && f.Lines.Last()=="C\t3\twrld ok ");
                f.Engine.Reply("S\t3\t4\t4\twrld\tworld\t1");
                f.TypeText("xt "); f.Step(50);
                Assert(f.Edits==2 && f.Lines.Any(x=>x.EndsWith("\tnext")));
            });
            Test("right ctrl configuration and no undo on auto-repeat", delegate {
                var f=new MemoryField(new Options { UndoKey=Vks.RControl });
                f.Start(); f.TypeText("wrld ok "); Apply(f);
                f.Undo();
                f.Press(Vks.RControl); f.Press(Vks.RControl); f.Press(Vks.RControl,false);
                f.Step(400); Assert(f.Edits==1);
                f.Undo(Vks.RControl); Assert(f.Edits==2);
            });
            Test("AltGr chord cancels second tap", delegate {
                var f=Session(); Apply(f);
                f.Press(Vks.RMenu); f.Press(Vks.RMenu,false);
                f.Press(Vks.LControl); f.Press(Vks.RMenu);
                f.Key(new KeyEvent{ Vk='E', Down=true, Ctrl=true, Alt=true, AltGr=true });
                f.Press(Vks.RMenu,false); f.Press(Vks.LControl,false);
                f.TypeText(" "); f.Step(50);
                Assert(f.Edits==1 && f.Text.EndsWith("é "));
            });
            Test("dead key blocks correction until composition", delegate {
                var f=Session();
                f.Key(new KeyEvent { Vk=0xDE, Shift=true, Down=true });
                Apply(f); Assert(f.Edits==0);
                f.TypeText("u "); f.Step(31); f.Step(21);
                Assert(f.Text=="world ok ü " && f.Edits==1);
                f.Undo(); Assert(f.Text=="wrld ok ü ");
            });
            Test("partial suffix unavailable defers until boundary", delegate {
                var f=Session("wrld ok n");
                f.Readable=false; Apply(f); Assert(f.Edits==0);
                f.Readable=true; f.TypeText("ow "); f.Step(31); f.Step(21);
                Assert(f.Text=="world ok now ");
            });
            Test("mismatch, unavailable, selection, word tail and stale generation", delegate {
                for (int i=0;i<5;i++) {
                    var f=Session();
                    if (i==0) f.Text="wrld no ";
                    if (i==1) f.Readable=false;
                    if (i==2) f.Selection=true;
                    if (i==3) { f.Text="x"+f.Text; f.Caret++; }
                    if (i==4) f.Engine.FocusChanged();
                    Apply(f); Assert(f.Edits==0 && !f.Engine.Holding);
                }
            });
            Test("failed read-back invalidates undo and pending fixes", delegate {
                var f=Session(); Fix(f); f.Step(31);
                f.Text="world no "; f.Step(21); f.Undo(); Apply(f);
                Assert(f.Edits==1 && !f.Lines.Any(l=>l.StartsWith("U\t")));
            });
            Test("typing during preflight invalidates its snapshot", delegate {
                var f=Session(); f.Hang=true; Fix(f); f.Step(31);
                f.TypeText("new"); f.Hang=false; f.Step(); Assert(f.Edits==0);
                f.Step(35); f.Step(25);
                Assert(f.Text=="world ok new" && f.Edits==1);
            });
            Test("focus changes during send and before commit", delegate {
                var f=Session(); f.DuringSend=f.Engine.FocusChanged; Apply(f);
                Assert(f.Text=="wrld ok " && !f.Engine.Holding);
                f=Session(); f.Hang=true; Fix(f); f.Step(31);
                f.Present=false; f.Hang=false; f.Step(); Assert(f.Edits==0);
            });
            Test("fast input through send and read-back", delegate {
                var f=Session();
                f.DuringSend=delegate { f.TypeText("fast "); };
                Fix(f); f.Step(31); f.TypeText("and "); f.Step(21);
                Assert(f.Text=="world ok fast and " && f.Caret==f.Text.Length);
                Assert(f.Lines.Any(x=>x.EndsWith("\tfast")) && f.Lines.Any(x=>x.EndsWith("\tand")));
            });
        }

        // The helper finishes hard words while the user types on.
        static void Late() {
            Test("late fix left of an applied one, both undoable in order", delegate {
                var f=Session("tot ype wrld ok ");
                f.Engine.Reply("S\t2\t3\t3\twrld\tworld\t1"); f.Step(31); f.Step(21);
                Assert(f.Text=="tot ype world ok ");
                f.TypeText("and mo");
                f.Engine.Reply("S\t2\t1\t2\ttot ype\tto type\t1"); f.Step(31); f.Step(21);
                Assert(f.Text=="to type world ok and mo" && f.Caret==f.Text.Length && f.Edits==2);
                f.Undo(); Assert(f.Text=="tot ype world ok and mo");
                Assert(f.Lines.Contains("U\ttot ype\tto type"));
            });
            Test("late fix out of reach is skipped and keeps the context", delegate {
                var f=Session();
                f.TypeText("these words are typed long before an answer finally arrives here ");
                int lines=f.Lines.Count;
                Fix(f); f.Step(31); f.Step(21);
                Assert(f.Edits==0 && f.Lines.Count==lines && f.Engine.Active);
                Assert(f.Engine.Stats.Get("out of reach")==1);
                f.TypeText("wrld ok ");
                int id=f.Lines.Where(l=>l.EndsWith("\twrld")).Select(l=>Int32.Parse(l.Split('\t')[2])).Last();
                f.Engine.Reply("S\t2\t"+id+"\t"+id+"\twrld\tworld\t1"); f.Step(31); f.Step(21);
                Assert(f.Edits==1 && f.Text.EndsWith(" here world ok "));
            });
            Test("late fix for a withdrawn, retyped or sent word is ignored", delegate {
                var f=Session("wrld ok");
                for (int i=0;i<7;i++) f.Press(Vks.Back);
                f.TypeText("wrld ok "); Fix(f); f.Step(50);
                Assert(f.Edits==0 && f.Text=="wrld ok ");
                f=Session(); f.Press(Vks.Return); f.Engine.Reply("D\t2"); f.Step();
                f.TypeText("wrld ok "); Fix(f); f.Step(50);
                Assert(f.Edits==0 && f.Text=="wrld ok \nwrld ok ");
            });
            Test("preview accepts late fixes in any order, each word once", delegate {
                var d=new Draft(delegate { });
                string text="tot ype wrld ok ";
                d.Update(text,false);
                var fix=d.Accept(text,"S\t1\t3\t3\twrld\tworld\t1");
                Assert(fix.Start==8);
                text="tot ype world ok ";
                Assert(d.Accept(text,"S\t1\t3\t3\tworld\twould\t1")==null);
                Assert(d.Accept(text,"S\t1\t2\t3\type world\ttype world\t1")==null);
                fix=d.Accept(text,"S\t1\t1\t2\ttot ype\tto type\t1");
                Assert(fix.Start==0);
                text="to type world ok now ";
                d.Update(text,false);
                fix=d.Accept(text,"S\t1\t5\t5\tnow\tnew\t1");
                Assert(fix!=null && fix.Start==17);
                Assert(d.Accept(text,"S\t2\t4\t4\tok\toh\t1")==null);
            });
        }

        // This program, started by Brain in place of the helper.
        static int FakeHelper() {
            var input=new System.IO.StreamReader(Console.OpenStandardInput(),new System.Text.UTF8Encoding(false));
            var output=new System.IO.StreamWriter(Console.OpenStandardOutput(),new System.Text.UTF8Encoding(false)) { AutoFlush=true, NewLine="\n" };
            string line;
            int owed=0;
            bool slow=false, first=true;
            while ((line=input.ReadLine())!=null) {
                if (first && line!="Q") { first=false; continue; } // possibly a BOM
                first=false;
                if (line=="P\t1\t1\tslow") slow=true;
                if (line=="R\t2" || line=="F\t1") {
                    // A reset or Return must get through without a Q.
                    if (line=="F\t1" && slow && owed==2) output.WriteLine("D\t1");
                    slow=false;
                    for (; owed>0; owed--) output.WriteLine("Q");
                }
                if (line=="F\t9") return 3; // crash
                if (line!="Q") continue;
                if (slow) { owed++; continue; }
                output.WriteLine("Q");
                new System.Threading.Timer(delegate { lock (output) output.WriteLine("S\tlate"); },null,30,-1);
            }
            return 0;
        }

        static void Pipe() {
            string self=System.Reflection.Assembly.GetExecutingAssembly().Location;
            Func<System.Collections.Concurrent.BlockingCollection<string>,string> take=delegate(System.Collections.Concurrent.BlockingCollection<string> q) {
                string line;
                return q.TryTake(out line,10000) ? line : "nothing";
            };
            Test("pipe delivers late lines, and a reset overtakes a slow decision", delegate {
                var q=new System.Collections.Concurrent.BlockingCollection<string>();
                using (var b=new Brain(q.Add,AppDomain.CurrentDomain.BaseDirectory,self)) {
                    Assert(take(q)=="ready" && take(q)=="S\tlate");
                    b.Send(1,"R\t1"); b.Send(1,"P\t1\t1\tword"); b.Send(1,"B\t1");
                    Assert(take(q)=="S\tlate"); // after its Q, unasked
                    b.Send(1,"P\t1\t1\tslow"); b.Send(1,"B\t1");
                    b.Send(1,"P\t1\t2\tstale"); b.Send(1,"B\t1");
                    System.Threading.Thread.Sleep(150);
                    string none;
                    Assert(!q.TryTake(out none) && !b.Stalled);
                    b.Send(2,"R\t2"); b.Send(2,"B\t2");
                    Assert(take(q)=="S\tlate");
                    b.Send(2,"F\t9");
                    Assert(take(q)=="failed");
                }
            });
            Test("Return overtakes two pending pings without resetting the context", delegate {
                var q=new System.Collections.Concurrent.BlockingCollection<string>();
                using (var b=new Brain(q.Add,AppDomain.CurrentDomain.BaseDirectory,self)) {
                    Assert(take(q)=="ready" && take(q)=="S\tlate");
                    b.Send(1,"R\t1"); b.Send(1,"P\t1\t1\tslow"); b.Send(1,"B\t1");
                    b.Send(1,"P\t1\t2\tword"); b.Send(1,"B\t1");
                    b.Send(1,"F\t1");
                    Assert(take(q)=="D\t1");
                }
            });
            Test("pipe leaves no process behind", delegate {
                var q=new System.Collections.Concurrent.BlockingCollection<string>();
                string name=System.IO.Path.GetFileNameWithoutExtension(self);
                int before=System.Diagnostics.Process.GetProcessesByName(name).Length;
                var b=new Brain(q.Add,AppDomain.CurrentDomain.BaseDirectory,self);
                Assert(take(q)=="ready");
                b.Send(1,"P\t1\t1\tslow"); b.Send(1,"B\t1"); // Dispose while waiting
                System.Threading.Thread.Sleep(50);
                b.Dispose();
                System.Threading.Thread.Sleep(100);
                Assert(System.Diagnostics.Process.GetProcessesByName(name).Length==before);
            });
        }

        static void Returns() {
            Test("empty, modified and shadow Return never held", delegate {
                var f=Session(""); Assert(!f.Press(Vks.Return));
                f=Session(); Assert(!f.Key(new KeyEvent { Vk=Vks.Return, Down=true, Ctrl=true }));
                f=new MemoryField(new Options{Shadow=true}); f.Start(); f.TypeText("wrld ok ");
                Apply(f); Assert(!f.Press(Vks.Return) && f.Edits==0 && f.Lines.Contains("F\t2"));
            });
            Test("D before tick, empty flush has no settling delay", delegate {
                var f=Session("hello"); Assert(f.Press(Vks.Return));
                var flush=f.Lines.Last().Split('\t');
                Assert(flush.Length==3 && flush[0]=="F" && flush[1]=="2" && Int64.Parse(flush[2])>0);
                f.Engine.Reply("D\t2"); f.Step(0);
                Assert(f.Text=="hello\n" && !f.Engine.Holding);
            });
            Test("Return, stale D, last word, slow pause, held typing", delegate {
                var f=Session("wrld"); f.Field.Pause=300;
                Assert(f.Press(Vks.Return)); f.Press(Vks.Return,false); f.TypeText("z");
                f.Engine.Reply("D\t1"); f.Step(10); Assert(f.Engine.Holding);
                Fix(f); f.Engine.Reply("D\t2"); f.Step(21); f.Step(11);
                Assert(f.Text=="world\nz" && f.Replayed.Count==4);
                f.TypeText("zz "); Assert(f.Lines.Any(l=>l.EndsWith("\tzzz")));
            });
            Test("110 ms timeout, identical next line ignores late replies", delegate {
                var f=Session("wrld"); f.Press(Vks.Return);
                f.Step(109); Assert(f.Engine.Holding);
                f.Step(1); Assert(!f.Engine.Holding);
                f.TypeText("wrld"); Fix(f); f.Press(Vks.Return);
                f.Engine.Reply("D\t2"); f.Step(40); Assert(f.Engine.Holding);
                f.Step(70); Assert(f.Text=="wrld\nwrld\n" && f.Edits==0);
            });
            Test("Return includes read-back and ignores a proposal after D", delegate {
                var f=Session("wrld"); f.Press(Vks.Return);
                f.Engine.Reply("D\t2"); Fix(f); f.Step(40);
                Assert(f.Edits==0 && f.Text=="wrld\n");
                f=Session("wrld"); f.Press(Vks.Return); Fix(f); f.Engine.Reply("D\t2");
                f.Step(85); f.Hang=true; f.Step(10); f.Step(15);
                Assert(f.Edits==1 && !f.Engine.Holding && f.Text=="world\n");
            });
            Test("Return during an ordinary edit shortens its read-back too", delegate {
                var f=Session(); Fix(f); f.Step(31); f.Hang=true;
                Assert(f.Press(Vks.Return)); f.Step(110);
                Assert(!f.Engine.Holding && f.Text.EndsWith("\n"));
            });
            Test("Return finishes a deferred merge left of an applied fix", delegate {
                var f=Session("he llo wrld ok ");
                f.Engine.Reply("S\t2\t3\t3\twrld\tworld\t1"); f.Step(31); f.Step(21);
                Assert(f.Text=="he llo world ok ");
                f.Press(Vks.Return);
                f.Engine.Reply("S\t2\t1\t2\the llo\thello\t1"); f.Engine.Reply("D\t2");
                f.Step(31); f.Step(11);
                Assert(f.Text=="hello world ok \n" && f.Caret==f.Text.Length && f.Edits==2);
            });
            Test("late preflight never starts an edit", delegate {
                var f=Session("wrld"); f.Press(Vks.Return); Fix(f); f.Engine.Reply("D\t2");
                f.Hang=true; f.Step(80); f.Step(30); f.Hang=false; f.Step();
                Assert(f.Edits==0 && f.Text=="wrld\n");
            });
            Test("click and foreground switch cancel only Return downs", delegate {
                for (int i=0;i<3;i++) {
                    var f=Session("wrld"); f.Press(Vks.Return); f.TypeText("z"); f.Press(Vks.Return,false);
                    if (i==0) f.Engine.FocusChanged();
                    if (i==1) f.Present=false;
                    if (i==2) f.BeforeReplay=delegate { f.Present=false; };
                    f.Step(111);
                    Assert(f.Text=="wrldz" && f.Replayed.Count==3 && !f.Replayed.Last().Down);
                }
            });
            Test("helper failure, off switch and exit release same-field Return", delegate {
                for (int i=0;i<3;i++) {
                    var f=Session("wrld"); f.Press(Vks.Return); f.Press(Vks.Return,false);
                    if (i==0) f.Engine.Reply("failed");
                    if (i==1) f.Engine.Toggle();
                    if (i==2) f.Engine.Exit();
                    f.Step(); Assert(!f.Engine.Holding && f.Text=="wrld\n" && !f.Engine.Active);
                }
            });
        }

        static void Safety() {
            Test("off during a modifier chord cannot replay an unmatched modifier down", delegate {
                var f=Session(); Fix(f); f.Step(31);
                f.Press(Vks.LControl); f.Engine.Toggle(); Assert(f.Press(Vks.LControl,false));
                f.Step(); Assert(!f.Engine.Holding && f.Replayed.Count==2 && !f.Replayed.Last().Down);
            });
            Test("foreign Return passes directly even during an edit", delegate {
                var f=Session(); Fix(f); f.Step(31);
                Assert(!f.Key(new KeyEvent{ Vk=Vks.Return, Down=true, Injected=true }));
                f.Step(); Assert(f.Replayed.Count==0 && !f.Engine.Holding);
            });
            Test("delivery after SendInput returns drains new arrivals in order", delegate {
                var f=Session(); f.DelayReplay=true; Fix(f); f.Step(31);
                f.TypeText("ab"); f.Step(21);
                Assert(f.Engine.Holding && f.Text=="world ok ");
                f.TypeText("c"); f.DeliverReplay(); f.Step(); f.DeliverReplay();
                Assert(!f.Engine.Holding && f.Text=="world ok abc" && f.Replayed.Count==6);
            });
            Test("delayed Return delivery rechecks focus and still releases keys", delegate {
                var f=Session(); f.DelayReplay=true; f.Press(Vks.Return);
                f.Press(Vks.Return,false); f.Engine.Reply("D\t2"); f.Step();
                f.Engine.FocusChanged(); f.DeliverReplay(); f.Step();
                Assert(!f.Engine.Holding && f.Replayed.Count==1 && !f.Replayed[0].Down);
            });
            Test("partial insertion retries only the unsent tail including modifier up", delegate {
                var f=Session(); Fix(f); f.Step(31);
                f.Press(Vks.LShift); f.TypeText("XY"); f.Press(Vks.LShift,false);
                f.FirstInsertion=3; f.Step(21);
                Assert(!f.Engine.Failed && f.Replayed.Count==6 && f.Text=="world ok XY" &&
                       !f.Replayed.Last().Down && f.Replayed.Last().Vk==Vks.LShift);
            });
            Test("deadline releases even if Windows never acknowledges replay", delegate {
                var f=Session(); f.DelayReplay=true; f.Press(Vks.Return);
                f.Step(110); f.Step(40); Assert(f.Engine.Holding);
                f.Step(1960);
                Assert(f.Engine.Failed && !f.Engine.Holding && !f.Press('A'));
            });
            Test("late provider replies cannot authorize edits after a timeout", delegate {
                var f=Session(); f.Hang=true; Fix(f); f.Step(31); f.Step(91);
                f.Hang=false; f.Step(); Assert(f.Edits==0 && !f.Engine.Holding);
            });
            Test("hosted focus requires both processes, provider and top-level pause", delegate {
                var target=new Target { TopPid=10, FocusPid=20, Thread=30 };
                Assert(target.Matches(10,20,30) && !target.Matches(20,20,30) &&
                       !target.Matches(10,10,30) && !target.Matches(10,20,40));
                Assert(target.Provider(20) && !target.Provider(10) && !target.Provider(0));
                var app=new Policy.Window { Image="WhatsApp", Class="Native" };
                var web=new Policy.Window { Image="msedgewebview2", Class="Renderer" };
                Assert(Policy.Pause(app,web,false,UsIntl.Layout)==300);
                app.Image="ApplicationFrameHost";
                Assert(Policy.Pause(app,web,false,UsIntl.Layout)==30);
                foreach (var w in new[] {app,web}) {
                    string image=w.Image;
                    foreach (string name in new[] {"WindowsTerminal","code","1password","KeePassXC","mstsc","VirtualBoxVM",""}) {
                        w.Image=name;
                        Assert(Policy.Pause(app,web,false,UsIntl.Layout)==null);
                    }
                    w.Image=image;
                    w.Elevated=true;
                    Assert(Policy.Pause(app,web,false,UsIntl.Layout)==null);
                    w.Elevated=false;
                }
                Assert(Policy.Pause(app,null,false,UsIntl.Layout)==null);
                Assert(Policy.Pause(app,web,true,UsIntl.Layout)==null);
                Assert(Policy.Pause(app,web,false,0x409)==null);
            });
            Test("maximized and framed windows versus borderless full screen", delegate {
                Assert(!Policy.Full(true,true,0) && !Policy.Full(true,true,0xCF0000));
                Assert(!Policy.Full(true,false,0xCF0000) && !Policy.Full(false,false,0));
                Assert(Policy.Full(true,false,0x80000000));
            });
            Test("read-only, mixed, ambiguous and nonstandard writable text", delegate {
                Assert(!Policy.Writable(true,false,null,null));
                Assert(!Policy.Writable(true,false,null,true));
                Assert(!Policy.Writable(true,false,false,true));
                Assert(!Policy.Writable(true,false,true,false));
                Assert(!Policy.Writable(true,false,false,new object()));
                Assert(Policy.Writable(true,false,false,null) && Policy.Writable(true,false,null,false));
                Assert(Policy.Writable(false,true,null,false) && !Policy.Writable(false,true,false,null));
                Assert(!Policy.Writable(false,true,true,false) && !Policy.Writable(false,false,false,false));
            });
            Test("password and native read-only exclusions precede capture", delegate {
                Assert(!Policy.Editable(true,true,true) && !Policy.Editable(null,true,true));
                Assert(!Policy.Editable(false,false,true) && !Policy.Editable(false,true,false));
                Assert(!Policy.SafeControl("RichEdit50W",0x20) && !Policy.SafeControl("Edit",0x800));
                Assert(Policy.SafeControl("Edit",0x50000000));
                var f=new MemoryField {Eligible=false};
                f.Start(); f.TypeText("synthetic "); Assert(!f.Press(Vks.Return));
                Assert(f.Reads==0 && f.Lines.All(l=>l.StartsWith("R\t")));
            });
            Test("click, caret, shortcut and navigation discard history", delegate {
                for (int i=0;i<4;i++) {
                    var f=Session(); f.Step(200);
                    if (i==0) f.Engine.FocusChanged();
                    if (i==1) f.Engine.CaretChanged();
                    if (i==2) f.Key(new KeyEvent{Vk='C',Down=true,Ctrl=true});
                    if (i==3) f.Press(Vks.Left);
                    Apply(f); Assert(f.Edits==0);
                }
            });
            Test("hook loss before send and periodic recovery", delegate {
                var f=Session(); f.Healthy=false; Apply(f);
                Assert(f.Edits==0 && !f.Engine.Holding && f.Healthy);
                f.Step(50); Assert(f.Engine.Active);
                f.Healthy=false; f.Step(5001); f.Step(41);
                Assert(f.Engine.Stats.Get("hook lost")==2 && f.Engine.Active);
            });
            Test("failed insertion and hung provider fail open", delegate {
                var f=Session(); f.Refuse=true; Apply(f);
                Assert(f.Engine.Failed && !f.Press('A'));
                f=Session(); Fix(f); f.Step(31); f.Hang=true; f.TypeText("a");
                f.Step(250); Assert(!f.Engine.Holding && f.Text=="world ok a");
                f.Hang=false; f.Step(); Assert(f.Edits==1);
            });
            Test("off and on invalidate old proposals", delegate {
                var f=Session(); f.Engine.Toggle(); Apply(f);
                Assert(!f.Engine.Active && f.Edits==0);
                f.Engine.Toggle(); f.Step(41); Apply(f); Assert(f.Engine.Active && f.Edits==0);
            });
            Test("expired, full, inactive and failed holds drain before the next physical edge", delegate {
                for (int mode=0;mode<7;mode++) {
                    var f=Session(); Fix(f); f.Step(31); f.Delivered.Clear();
                    f.Press(Vks.LShift); f.Press('A');
                    if (mode==0) f.Now+=251;
                    if (mode==1) for (int j=0;j<260;j++) f.Press('X');
                    if (mode==2) f.Engine.Toggle();
                    if (mode==3) f.Engine.Fail();
                    if (mode==4) f.Engine.FocusChanged();
                    if (mode==5) f.Present=false;
                    if (mode==6) f.Engine.RequestExit();
                    Assert(f.Press('A',false) && f.Press('B') && f.Press(Vks.LShift,false));
                    Assert(f.Delivered.Count==0);
                    f.Step();
                    Assert(!f.Engine.Holding && f.Delivered.Count==(mode==1 ? 265 : 5));
                    Assert(f.Delivered[0].Vk==Vks.LShift && f.Delivered[1].Vk=='A' &&
                        f.Delivered.Last().Vk==Vks.LShift && !f.Delivered.Last().Down);
                }
            });
            Test("new Return during a focus drain has its own identity", delegate {
                var f=Session(); f.Press(Vks.Return); f.Engine.FocusChanged();
                f.Press('X'); f.Press(Vks.Return); f.Step();
                Assert(f.Text=="wrld ok x\n");
            });
            Test("reentrant arrivals follow repeated short writes, including a zero", delegate {
                var f=Session(); f.Press(Vks.Return); f.TypeText("abc");
                f.FirstInsertion=0; f.Limit=1;
                f.BeforeReplay=delegate { f.BeforeReplay=null; f.TypeText("d"); };
                f.Step(110); f.Step();
                Assert(f.Text=="wrld ok \nabcd" && !f.Engine.Holding);
            });
            Test("hotkeys consume only F10/F11 and preserve both sides of held chords", delegate {
                foreach (int hot in new[]{0x79,0x7A}) {
                    var f=Session(); f.Press(Vks.Return);
                    var chords=new Chords(vk=>false);
                    int[] edges={Vks.LControl,Vks.RControl,-Vks.LControl,Vks.RShift,hot,hot,-hot,-Vks.RControl,-Vks.RShift};
                    foreach (int e in edges)
                        Assert(chords.Filter(f.Engine,new KeyEvent { Vk=Math.Abs(e), Down=e>0 }));
                    Assert(!f.Engine.Enabled && f.Engine.ExitRequested==(hot==0x79));
                    f.Step();
                    Assert(!f.Engine.Holding && f.Replayed.Skip(1).Select(k=>k.Down?k.Vk:-k.Vk)
                        .SequenceEqual(edges.Where(e=>Math.Abs(e)!=hot)));
                }
            });
            Test("1000 timed bursts with focus, failure, toggle and partial delayed replay", delegate {
                for (int seed=4711;seed<5711;seed++) {
                    try { Burst(seed); }
                    catch { Console.WriteLine("seed={0}",seed); throw; }
                }
            });
        }

        static void Burst(int seed) {
            var random=new Random(seed);
            int[] vks={'A','Z',Vks.Return,Vks.RShift,Vks.LControl,Vks.RMenu,Vks.Back,Vks.Space,Vks.Left,0xDE};
            var f=Session(); Fix(f); f.Step(31); f.Delivered.Clear();
            f.DelayReplay=true;
            f.Limit=random.Next(1,6);
            var expected=new List<KeyEvent>();
            var pressed=new HashSet<int>();
            int serial=0;
            Action<int,bool> edge=delegate(int vk,bool down) {
                var k=new KeyEvent { Vk=vk, Scan=++serial, Down=down, Extended=random.Next(2)==0 };
                if (down) pressed.Add(vk); else pressed.Remove(vk);
                expected.Add(k);
                f.Key(k);
            };
            int count=random.Next(20,120);
            for (int j=0;j<count;j++) {
                f.Now+=random.Next(1,12);
                switch (random.Next(18)) {
                    case 0:
                        // Only Return downs that have not reached the field
                        // when focus changes may disappear from the stream.
                        expected.RemoveAll(k=>k.Down && k.Vk==Vks.Return && !f.Delivered.Contains(k));
                        f.Engine.FocusChanged(); break;
                    case 1: f.Engine.Toggle(); break;
                    case 2: f.Engine.Reply("failed"); break;
                    case 3: f.Now+=155; break;
                    case 4: f.FirstInsertion=0; break;
                }
                int vk=vks[random.Next(vks.Length)];
                edge(vk,!pressed.Contains(vk) || random.Next(4)==0);
                if (random.Next(3)==0) f.Step();
                if (random.Next(3)==0 || j%6==0) f.DeliverReplay(random.Next(1,6));
                CheckOrder(expected,f,false);
            }
            foreach (int vk in pressed.ToArray()) edge(vk,false);
            f.DelayReplay=false;
            for (int i=0;i<100 && f.Engine.Holding;i++) { f.DeliverReplay(); f.Step(10); }
            f.DeliverReplay();
            CheckOrder(expected,f,true);
            foreach (var group in f.Delivered.Where(k=>Vks.IsModifier(k.Vk)).GroupBy(k=>k.Vk))
                Assert(!group.Last().Down);
        }

        static void CheckOrder(List<KeyEvent> expected, MemoryField f, bool final) {
            if (final ? !f.Engine.Holding && expected.SequenceEqual(f.Delivered) :
                f.Delivered.Count<=expected.Count && (f.Delivered.Count==0 ||
                f.Delivered.Last().Scan==expected[f.Delivered.Count-1].Scan)) return;
            Console.WriteLine("time={0} holding={1} expected={2} delivered={3}\n{4}",f.Now,f.Engine.Holding,
                String.Join(",",expected.Select(k=>k.Scan)),String.Join(",",f.Delivered.Select(k=>k.Scan)),
                f.Engine.Stats.Report());
            throw new InvalidOperationException("physical stream mismatch");
        }

        sealed class Child : IChild {
            public Action<string> Reply;
            public readonly List<string> Lines=new List<string>();
            public bool Stalled { get; set; }
            public bool Stopped;
            public void Send(int gen,string line) { Assert(!Stopped); Lines.Add(line); }
            public void Dispose() { Stopped=true; }
        }
        sealed class Rig : IDisposable {
            public readonly MemoryField Field;
            public readonly List<Child> Children=new List<Child>();
            public Child Current { get { return Children.Last(); } }
            readonly Jobs jobs=new Jobs(()=>true);
            readonly Supervisor supervisor;
            readonly MemoryField time=new MemoryField();
            public Rig() {
                supervisor=new Supervisor(time,jobs.Post,false,delegate(Action<string> reply) {
                    var child=new Child { Reply=reply };
                    Children.Add(child);
                    return child;
                });
                Field=new MemoryField(null,supervisor);
                Step(0);
            }
            public void Step(int ms=0) {
                time.Now+=ms;
                jobs.Drain();
                supervisor.Tick(Field.Engine);
                Field.Step(ms);
            }
            public void Dispose() { supervisor.Dispose(); }
        }
        static void Recovery() {
            Test("wake on jobs and urgent drains without timer or inline callbacks", delegate {
                int wakes=0, ran=0;
                var jobs=new Jobs(delegate { wakes++; return true; });
                for (int i=0;i<33;i++) jobs.Post(delegate { ran++; });
                Assert(wakes==1 && ran==0);
                jobs.Drain(); Assert(ran==32 && wakes==2);
                jobs.Drain(); Assert(ran==33);
                var f=Session();
                f.Engine.Wake+=jobs.Wake;
                f.Press(Vks.Return);
                jobs.Post(delegate { f.Engine.Reply("D\t2"); });
                Assert(wakes==3 && f.Engine.Holding);
                jobs.Drain(); f.Engine.Tick(); Assert(!f.Engine.Holding);
                f.TypeText("next"); f.Press(Vks.Return); f.Engine.Toggle();
                Assert(wakes==4);
                var fallback=new Jobs(()=>false);
                fallback.Post(delegate { ran++; }); fallback.Drain(); Assert(ran==34);
            });
            Test("crash drains Return, ignores late replies and restores vetoes before context", delegate {
                using (var rig=new Rig()) {
                    var f=rig.Field;
                    var old=rig.Current;
                    old.Reply("ready"); rig.Step(41);
                    f.TypeText("wrld ok "); Apply(f); f.Undo();
                    f.Press(Vks.Return);
                    old.Reply("failed"); old.Reply("failed"); old.Reply("ready");
                    rig.Step();
                    Assert(old.Stopped && !f.Engine.Ready && !f.Engine.Failed && f.Text.EndsWith("\n"));
                    Assert(!f.Press('A') && f.Engine.Stats.Get("helper lost")==1);
                    rig.Step(999); Assert(rig.Children.Count==1);
                    rig.Step(1); old.Reply("ready"); rig.Step(); Assert(!f.Engine.Ready);
                    rig.Current.Reply("ready"); rig.Step(41);
                    Assert(f.Engine.Active && rig.Current.Lines[0]=="U\twrld\tworld" &&
                        rig.Current.Lines[1].StartsWith("R\t"));
                    old.Reply("failed"); rig.Step(); Assert(f.Engine.Active);
                }
            });
            Test("stalls obey three starts per minute, then stop with keyboard free", delegate {
                using (var rig=new Rig()) {
                    for (int i=0;i<3;i++) {
                        rig.Current.Reply("ready"); rig.Step(41);
                        rig.Current.Stalled=true; rig.Step(15001);
                        Assert(rig.Current.Stopped && !rig.Field.Engine.Ready && !rig.Field.Press('B'));
                        rig.Step(1000);
                    }
                    Assert(rig.Children.Count==3 && rig.Field.Engine.Failed && !rig.Field.Press('C'));
                }
            });
            Test("old starts expire and a paused session stays paused after recovery", delegate {
                using (var rig=new Rig()) {
                    rig.Field.Engine.Toggle();
                    for (int i=0;i<4;i++) {
                        rig.Current.Reply("ready"); rig.Step(60001);
                        Assert(!rig.Field.Engine.Active && rig.Field.Engine.Ready);
                        rig.Current.Reply("failed"); rig.Step(); rig.Step(1000);
                    }
                    Assert(rig.Children.Count==5 && !rig.Field.Engine.Failed);
                }
            });
            Test("three hung handshakes terminate even outside the rolling window", delegate {
                using (var rig=new Rig()) {
                    for (int i=0;i<3;i++) {
                        rig.Step(119999); Assert(!rig.Current.Stopped);
                        rig.Step(1); Assert(rig.Current.Stopped && !rig.Field.Press('Z'));
                        rig.Step(1000);
                    }
                    Assert(rig.Field.Engine.Failed && rig.Children.Count==3);
                }
            });
        }

        static int Main(string[] args) {
            try {
                if (args.Length>2 && args[0]=="--span") return FakeHelper();
                Buffer(); Edits(); Late(); Returns(); Safety(); Recovery(); Pipe();
                Console.WriteLine("PASS {0} offline scenarios",count);
                return args.Length==2 ? Offline.Run(args[0],args[1]) : 0;
            } catch (Exception ex) { Console.WriteLine(ex); return 1; }
        }
    }
}
