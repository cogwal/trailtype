using System;
using System.Collections.Generic;
using System.Drawing;
using System.Windows.Forms;
using System.Runtime.InteropServices;
using System.Reflection;

[assembly: AssemblyTitle("Trailtype")]
[assembly: AssemblyProduct("Trailtype")]
[assembly: AssemblyVersion("0.1.0.0")]

namespace Trailtype {
    sealed class Editor : Form {
        readonly TextBox pad = new TextBox();
        readonly Label note = new Label(), state = new Label(), counter = new Label();
        readonly Button undo, check, copy;
        readonly Timer idle = new Timer { Interval = 800 };
        readonly Stack<Patch> history = new Stack<Patch>();
        readonly Color pine = Color.FromArgb(16, 93, 79);
        readonly Color ink = Color.FromArgb(28, 48, 47);
        Brain brain;
        Draft draft;
        bool applying, failed, ready;
        int fixes;
        string previous = "";

        static Label Caption(string text, int size, FontStyle style, Color color) {
            return new Label { Text = text, AutoSize = true, Font = new Font("Segoe UI",size,style),
                ForeColor = color, Margin = new Padding(0,0,0,8), UseMnemonic = false };
        }
        Button Command(string text, bool primary, Action action) {
            var button = new Button { AutoSize=true, AutoSizeMode=AutoSizeMode.GrowAndShrink,
                Padding=new Padding(12,5,12,5), Margin=new Padding(0,0,10,0),
                FlatStyle=FlatStyle.Flat, Text=text, ForeColor=primary ? Color.White : ink,
                BackColor=primary ? pine : Color.White };
            button.FlatAppearance.BorderColor = primary ? pine : Color.FromArgb(202,214,209);
            button.Click += delegate { action(); pad.Focus(); };
            return button;
        }
        public Editor() {
            Text = "Trailtype  ·  Windows preview";
            Font = new Font("Segoe UI",10);
            ForeColor = ink;
            BackColor = Color.FromArgb(245,248,246);
            StartPosition = FormStartPosition.CenterScreen;
            AutoScaleMode = AutoScaleMode.Dpi;
            MinimumSize = new Size(700,460);
            ClientSize = new Size(820,530);
            var layout = new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=1, RowCount=7,
                Padding=new Padding(28,22,28,24) };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
            for (int i=0; i<7; i++)
                layout.RowStyles.Add(i==3 ? new RowStyle(SizeType.Percent,100) : new RowStyle(SizeType.AutoSize));
            Controls.Add(layout);
            layout.Controls.Add(Caption("Trailtype",23,FontStyle.Bold,ink),0,0);
            layout.Controls.Add(Caption("Write here in English, Dutch or German. Corrections stay on this PC.",11,FontStyle.Regular,ink),0,1);
            state.AutoSize = true;
            state.ForeColor = pine;
            state.Text = "Loading the local model…";
            state.Margin = new Padding(0,4,0,14);
            layout.Controls.Add(state,0,2);
            var paper = new Panel { Dock=DockStyle.Fill, BackColor=Color.White, Padding=new Padding(18), Margin=Padding.Empty };
            pad.Multiline = true;
            pad.AcceptsReturn = true;
            pad.BorderStyle = BorderStyle.None;
            pad.ScrollBars = ScrollBars.Vertical;
            pad.Dock = DockStyle.Fill;
            pad.Font = new Font("Segoe UI",15);
            pad.ForeColor = ink;
            pad.MaxLength = 10000;
            pad.AccessibleName = "Draft";
            paper.Controls.Add(pad);
            layout.Controls.Add(paper,0,3);
            note.Text = "Type a few words, then pause after a space or press Ctrl+Enter to check.";
            note.UseMnemonic = false;
            note.Dock = DockStyle.Fill;
            note.AutoEllipsis = true;
            note.Height = 27;
            note.Margin = new Padding(0,12,0,5);
            layout.Controls.Add(note,0,4);
            var bar = new FlowLayoutPanel { AutoSize=true, Dock=DockStyle.Fill, Margin=Padding.Empty };
            check = Command("Check now",true,Finish);
            undo = Command("Undo last fix",false,Undo);
            copy = Command("Copy text",false,Copy);
            bar.Controls.AddRange(new Control[]{check, undo, copy,
                Command("Clear",false,delegate { pad.Clear(); }),
                Command("Try example",false,Example)});
            layout.Controls.Add(bar,0,5);
            counter.AutoSize = true;
            counter.ForeColor = Color.FromArgb(70,91,90);
            counter.Margin = new Padding(0,14,0,0);
            layout.Controls.Add(counter,0,6);
            RefreshButtons();
            pad.TextChanged += delegate { if (!applying) Changed(); };
            idle.Tick += delegate { Finish(); };
            Shown += delegate {
                pad.Focus();
                try {
                    brain = new Brain(delegate(string message) {
                        if (IsDisposed || Disposing) return;
                        try { BeginInvoke(new Action<string>(Receive), message); }
                        catch (InvalidOperationException) { }
                    });
                    draft = new Draft(brain.Send);
                } catch (Exception) { Receive("failed"); }
            };
            FormClosed += delegate { idle.Dispose(); if (brain != null) brain.Dispose(); };
        }

        void RefreshButtons() {
            undo.Enabled = history.Count != 0;
            copy.Enabled = pad.TextLength != 0;
            check.Enabled = ready && !failed && pad.TextLength != 0;
            counter.Text = fixes + (fixes == 1 ? " correction" : " corrections") +
                "    ·    Ctrl+Shift+Z undoes a fix    ·    Only this window is checked";
        }
        void Changed() {
            idle.Stop();
            string text = pad.Text;
            if (!text.StartsWith(previous, StringComparison.Ordinal)) {
                history.Clear();
                // Do not leave a stale correction hint after a user edit.
                note.Text = "Press Ctrl+Enter to check the rest of the draft.";
            }
            previous = text;
            if (text.Length == 0) {
                history.Clear();
                fixes = 0;
                if (ready && !failed) { draft.Reset(); state.Text = "Ready  ·  Local CPU"; }
            } else if (ready && !failed) {
                draft.Update(text, false);
                if (Char.IsWhiteSpace(text[text.Length-1]) || ".!?".IndexOf(text[text.Length-1]) >= 0)
                    idle.Start();
            }
            RefreshButtons();
        }
        void Finish() {
            idle.Stop();
            if (failed || !ready || pad.TextLength == 0) return;
            state.Text = "Checking…";
            draft.Update(pad.Text,true);
        }
        void Example() {
            if (pad.TextLength > 0) pad.AppendText(Environment.NewLine);
            pad.AppendText("I thnik this works");
            Finish();
        }
        void Copy() {
            try { Clipboard.SetText(pad.Text); note.Text = "Copied to the clipboard."; }
            catch (ExternalException) { note.Text = "Clipboard busy. Try again."; }
        }
        void Replace(Patch fix) {
            int a = pad.SelectionStart, b = a + pad.SelectionLength;
            int delta = fix.After.Length - fix.Before.Length;
            Func<int,int> map = p => p <= fix.Start ? p :
                (p < fix.Start+fix.Before.Length ? fix.Start+fix.After.Length : p+delta);
            applying = true;
            try {
                pad.Select(fix.Start, fix.Before.Length);
                pad.SelectedText = fix.After;
                pad.Select(map(a), map(b)-map(a));
                previous = pad.Text;
            } finally { applying = false; }
        }
        void Undo() {
            if (history.Count == 0 || failed) return;
            var fix = history.Pop();
            var reverse = new Patch { Start=fix.Start, Before=fix.After, After=fix.Before };
            if (reverse.Matches(pad.Text)) {
                draft.Reject(fix);
                Replace(reverse);
                fixes--;
                note.Text = "Undone. This correction is blocked until you close Trailtype.";
                draft.Update(pad.Text,false);
                state.Text = "Ready  ·  Local CPU";
            }
            RefreshButtons();
        }
        void Receive(string line) {
            if (failed || IsDisposed) return;
            if (line == "failed") {
                failed = true;
                history.Clear();
                state.Text = "Helper unavailable. Check that the CPU supports AVX2 and reinstall the full preview.";
                state.ForeColor = Color.Firebrick;
                RefreshButtons();
            } else if (line == "ready") {
                ready = true;
                state.Text = "Ready  ·  Local CPU";
                Changed();
                Finish();
            } else if (line == "D\t"+draft.Id) {
                state.Text = "Checked  ·  Local CPU";
            } else {
                var fix = draft.Accept(pad.Text, line);
                if (fix == null) return;
                Replace(fix);
                history.Push(fix);
                fixes++;
                note.Text = fix.Before + "   →   " + fix.After;
                RefreshButtons();
            }
        }

        protected override bool ProcessCmdKey(ref Message msg, Keys keys) {
            if (keys == (Keys.Control | Keys.Enter)) { Finish(); return true; }
            if (keys == (Keys.Control | Keys.Shift | Keys.Z)) { Undo(); return true; }
            return base.ProcessCmdKey(ref msg,keys);
        }

        [STAThread]
        static int Main(string[] args) {
            if (args.Length == 1 && args[0] == "--self-test") return Checks.Run();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Editor());
            return 0;
        }
    }
}
