using System;
using System.Text.RegularExpressions;
using System.Windows.Automation;

// Called only for the specific Calculator window verified by the Windows worker.
class CalculatorDisplay {
    public static int Main(string[] args) {
        try {
            var window = AutomationElement.FromHandle(new IntPtr(long.Parse(args[0])));
            if (window.Current.ProcessId != int.Parse(args[1])) return 1;
            var field = window.FindFirst(TreeScope.Descendants,
                new PropertyCondition(AutomationElement.AutomationIdProperty, "CalculatorResults"));
            if (field == null) return 2;
            var value = Regex.Replace(field.Current.Name, @"[\s,\u200e\u200f\u202a-\u202e]", "");
            var match = Regex.Match(value, @"[-\u2212]?[0-9]+(?:\.[0-9]+)?$");
            if (!match.Success) return 3;
            Console.Write(match.Value.Replace('\u2212', '-'));
            return 0;
        } catch (Exception) { return 4; }
    }
}
