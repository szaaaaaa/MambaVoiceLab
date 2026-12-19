// Only the caller's dedicated, local Electron map window is eligible.
using System;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Automation;
class CuMapControl {
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr handle,out int pid);
    static IntPtr hwnd;
    static int pid;
    static void Verify(){
        int actual;
        if(GetForegroundWindow()!=hwnd || GetWindowThreadProcessId(hwnd,out actual)==0 || pid!=actual)
            throw new Exception("focus");
    }
    static AutomationElement Find(AutomationElement root,string label){
        var items=root.FindAll(TreeScope.Descendants,new PropertyCondition(AutomationElement.NameProperty,label));
        if(items.Count!=1)throw new Exception("count:"+items.Count);
        return items[0];
    }
    static int Main(string[] args){
        try {
            hwnd=new IntPtr(long.Parse(args[0]));
            pid=int.Parse(args[1]);
            Verify();
            var root=AutomationElement.FromHandle(hwnd);
            if(root.Current.ProcessId!=pid || !root.Current.Name.Contains("MambaVoiceLab"))return 2;
            switch(args[2]){
                case "locate":
                    var list=Find(root,"跳转到一个算子区域");
                    var expand=(ExpandCollapsePattern)list.GetCurrentPattern(ExpandCollapsePattern.Pattern);
                    Verify();
                    expand.Expand();
                    Thread.Sleep(120);
                    var target=Find(root,"B3a　门控递推");
                    Verify();
                    ((SelectionItemPattern)target.GetCurrentPattern(SelectionItemPattern.Pattern)).Select();
                    if(expand.Current.ExpandCollapseState==ExpandCollapseState.Expanded)expand.Collapse();
                    break;
                case "zoom":
                case "reset":
                    var button=Find(root,args[2]=="zoom"?"放大":"全图");
                    Verify();
                    ((InvokePattern)button.GetCurrentPattern(InvokePattern.Pattern)).Invoke();
                    break;
                case "scroll":
                    var main=Find(root,"全链路图，方向键平移，加减键缩放");
                    var pattern=(ScrollPattern)main.GetCurrentPattern(ScrollPattern.Pattern);
                    Verify();
                    pattern.Scroll(ScrollAmount.NoAmount,ScrollAmount.LargeIncrement);
                    break;
                default:return 3;
            }
            return 0;
        } catch(Exception e) { Console.Error.Write(e.GetType().Name+":"+e.Message); return 1; }
    }
}
