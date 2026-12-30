import Risley.P2SevenS000A0BoxPart002

namespace Risley.P2SevenS000A0Box

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

def b5996 : Ball := ⟨(-52952819067998439701881571546864128555043831751831911/3138550867693340381917894711603833208051177722232017256448), (5140802304714016874958691130248653042180747561051869/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h5996 : Certified box e5996 b5996 := .mul b5996 h86 h5986 (by decide +kernel)

def e5997 : Expr 14 := .add e5995 e5996

def b5997 : Ball := ⟨(-2179322001108394813592049697429335915210280563594112111/6277101735386680763835789423207666416102355444464034512896), (18947388943405048176096699920931689132577789591670981/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h5997 : Certified box e5997 b5997 := .add b5997 h5995 h5996 (by decide +kernel)

def e5998 : Expr 14 := .mul e115 e5997

def b5998 : Ball := ⟨(-1807513287240745870426058429926171957539060936077866679/3138550867693340381917894711603833208051177722232017256448), (65912289147868497143587038003854745367406918978403199/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h5998 : Certified box e5998 b5998 := .mul b5998 h115 h5997 (by decide +kernel)

def e5999 : Expr 14 := .mul e700 e689

def b5999 : Ball := ⟨(-5646054362139406424504872731486952971090217412151733/3138550867693340381917894711603833208051177722232017256448), (149147858764549448961526436614835894901692006005261/784637716923335095479473677900958302012794430558004314112)⟩

theorem h5999 : Certified box e5999 b5999 := .mul b5999 h700 h689 (by decide +kernel)

def e6000 : Expr 14 := .add e5998 e5999

def b6000 : Ball := ⟨(-453289835400721319212640825664414727627537788372504603/784637716923335095479473677900958302012794430558004314112), (67105472017984892735279249496773432526620455026445287/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6000 : Certified box e6000 b6000 := .add b6000 h5998 h5999 (by decide +kernel)

def e6001 : Expr 14 := .add e5983 e6000

def b6001 : Ball := ⟨(-1216741966343066268039894310654335832893943784587850839/1569275433846670190958947355801916604025588861116008628224), (93429099579363157030559789484223672631802522875311373/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6001 : Certified box e6001 b6001 := .add b6001 h5983 h6000 (by decide +kernel)

def e6002 : Expr 14 := .mul e173 e6001

def b6002 : Ball := ⟨(1772461137257975107431000958828766605166551778094200217/6277101735386680763835789423207666416102355444464034512896), (40518463849195807465027160457249609252298744405892979/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6002 : Certified box e6002 b6002 := .mul b6002 h173 h6001 (by decide +kernel)

def e6003 : Expr 14 := .mul e702 e1791

def b6003 : Ball := ⟨(1457618276996149866210202816030168163487236324435149/6277101735386680763835789423207666416102355444464034512896), (93680481411031184770373749424451483340702517113071/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6003 : Certified box e6003 b6003 := .mul b6003 h702 h1791 (by decide +kernel)

def e6004 : Expr 14 := .add e6002 e6003

def b6004 : Ball := ⟨(886959377767485628648605580822398386665019507209317683/3138550867693340381917894711603833208051177722232017256448), (41267907700484056943190150452645221119024364542797547/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6004 : Certified box e6004 b6004 := .add b6004 h6002 h6003 (by decide +kernel)

def e6005 : Expr 14 := .mul e122 e6004

def b6005 : Ball := ⟨(1442185838975962711109564146629566641580169975338354851/3138550867693340381917894711603833208051177722232017256448), (34959586063651187367065072593374327995281672463215159/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6005 : Certified box e6005 b6005 := .mul b6005 h122 h6004 (by decide +kernel)

def e6006 : Expr 14 := .mul e703 e707

def b6006 : Ball := ⟨(-3104575664416297451590920525319434298355755242678699/3138550867693340381917894711603833208051177722232017256448), (1654763608549841798447779077815131161958144284152803/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6006 : Certified box e6006 b6006 := .mul b6006 h703 h707 (by decide +kernel)

def e6007 : Expr 14 := .add e6005 e6006

def b6007 : Ball := ⟨(179885157913943301707246653263030900910226777511959519/392318858461667547739736838950479151006397215279002157056), (71573935735852216532577924264563787152521489210583121/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6007 : Certified box e6007 b6007 := .add b6007 h6005 h6006 (by decide +kernel)

def e6008 : Expr 14 := .mul e97 e5994

def b6008 : Ball := ⟨(-3537289939746721151580978948929388434476867764382812167/6277101735386680763835789423207666416102355444464034512896), (12215768869193606270852743143762075112153160739819327/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6008 : Certified box e6008 b6008 := .mul b6008 h97 h5994 (by decide +kernel)

def e6009 : Expr 14 := .mul e697 e678

def b6009 : Ball := ⟨(-25695882427500400043966090570069990892955141548042665/3138550867693340381917894711603833208051177722232017256448), (638261633577341411483695609291385104677624703746715/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6009 : Certified box e6009 b6009 := .mul b6009 h697 h678 (by decide +kernel)

def e6010 : Expr 14 := .add e6008 e6009

def b6010 : Ball := ⟨(-3588681704601721951668911130069528416262778047478897497/6277101735386680763835789423207666416102355444464034512896), (25069799371964553953189181896815535328983946183385369/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6010 : Certified box e6010 b6010 := .add b6010 h6008 h6009 (by decide +kernel)

def e6011 : Expr 14 := .mul e108 e5961

def b6011 : Ball := ⟨(-1276801445797746784942381164522212474485931355438597509/6277101735386680763835789423207666416102355444464034512896), (7481457490880022323282886997349625477524407903962915/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6011 : Certified box e6011 b6011 := .mul b6011 h108 h5961 (by decide +kernel)

def e6012 : Expr 14 := .mul e678 e697

def b6012 : Ball := ⟨(-25695882427500400043966090570069990892955141548042665/3138550867693340381917894711603833208051177722232017256448), (638261633577341411483695609291385104677624703746715/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6012 : Certified box e6012 b6012 := .mul b6012 h678 h697 (by decide +kernel)

def e6013 : Expr 14 := .add e6011 e6012

def b6013 : Ball := ⟨(-1328193210652747585030313345662352456271841638534682839/6277101735386680763835789423207666416102355444464034512896), (4059859562228681867383291303320505291101016303854815/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6013 : Certified box e6013 b6013 := .add b6013 h6011 h6012 (by decide +kernel)

def e6014 : Expr 14 := .add e6010 e6013

def b6014 : Ball := ⟨(-307304682203404346043701529733242554533413730375848771/392318858461667547739736838950479151006397215279002157056), (33189518496421917687955764503456545911185978791094999/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6014 : Certified box e6014 b6014 := .add b6014 h6010 h6013 (by decide +kernel)

def e6015 : Expr 14 := .mul e124 e6014

def b6015 : Ball := ⟨(-1483600190831303804040139277734192000241503224656165013/3138550867693340381917894711603833208051177722232017256448), (11364446065346608094184428099538389963794077572799629/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6015 : Certified box e6015 b6015 := .mul b6015 h124 h6014 (by decide +kernel)

def e6016 : Expr 14 := .mul e707 e703

def b6016 : Ball := ⟨(-3104575664416297451590920525319434298355755242678699/3138550867693340381917894711603833208051177722232017256448), (1654763608549841798447779077815131161958144284152803/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6016 : Certified box e6016 b6016 := .mul b6016 h707 h703 (by decide +kernel)

def e6017 : Expr 14 := .add e6015 e6016

def b6017 : Ball := ⟨(-23229761976495626585808284347804866164685296560919433/49039857307708443467467104868809893875799651909875269632), (47112547869936274175185491475968691017134454575351319/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6017 : Certified box e6017 b6017 := .add b6017 h6015 h6016 (by decide +kernel)

def e6018 : Expr 14 := .add e6007 e6017

def b6018 : Ball := ⟨(-5952937898021710979219621519408028407255594975395945/392318858461667547739736838950479151006397215279002157056), (14835810450723561338470426967566559771206992973241805/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6018 : Certified box e6018 b6018 := .add b6018 h6007 h6017 (by decide +kernel)

def e6019 : Expr 14 := .mul e129 e6018

def b6019 : Ball := ⟨(-21007609064560331259602716466929725548365641121177833/392318858461667547739736838950479151006397215279002157056), (106853232341569315994515581411623878563494154566775597/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6019 : Certified box e6019 b6019 := .mul b6019 h129 h6018 (by decide +kernel)

def e6020 : Expr 14 := .mul e709 e684

def b6020 : Ball := ⟨(3441660710209456613048675643308524375250124311732897487/6277101735386680763835789423207666416102355444464034512896), (177473544755157726011640386973501125468509293143224885/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6020 : Certified box e6020 b6020 := .mul b6020 h709 h684 (by decide +kernel)

def e6021 : Expr 14 := .add e6019 e6020

def b6021 : Ball := ⟨(3105538965176491312895032179837648766476274053794052159/6277101735386680763835789423207666416102355444464034512896), (391180009438296358000671549796748882595497602276776079/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6021 : Certified box e6021 b6021 := .add b6021 h6019 h6020 (by decide +kernel)

def e6022 : Expr 14 := .add e5976 e6021

def b6022 : Ball := ⟨(15211445512385748227478989426633199378150341156784767463/6277101735386680763835789423207666416102355444464034512896), (923607212956742992899156866454891389823317541528274097/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6022 : Certified box e6022 b6022 := .add b6022 h5976 h6021 (by decide +kernel)

def e6023 : Expr 14 := .mul e183 e5997

def b6023 : Ball := ⟨(1091907476147206786280211021814928101594126395767794727/3138550867693340381917894711603833208051177722232017256448), (5282713528686905984026130181443245931322362963464763/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6023 : Certified box e6023 b6023 := .mul b6023 h183 h5997 (by decide +kernel)

def e6024 : Expr 14 := .mul e700 e1816

def b6024 : Ball := ⟨(8982821923052258207024684155841969484219804153077415/6277101735386680763835789423207666416102355444464034512896), (1624272405892256301614845383412407618806904976839359/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6024 : Certified box e6024 b6024 := .mul b6024 h700 h1816 (by decide +kernel)

def e6025 : Expr 14 := .add e6023 e6024

def b6025 : Ball := ⟨(2192797774217465830767446727785698172672472595688666869/6277101735386680763835789423207666416102355444464034512896), (43885980635387504173823886834958375069385808684557463/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6025 : Certified box e6025 b6025 := .add b6025 h6023 h6024 (by decide +kernel)

def e6026 : Expr 14 := .mul e119 e6025

def b6026 : Ball := ⟨(99368130955748042949872896291651916161200286813434515/6277101735386680763835789423207666416102355444464034512896), (3547746683439430433844203455194621149669200496985177/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6026 : Certified box e6026 b6026 := .mul b6026 h119 h6025 (by decide +kernel)

def e6027 : Expr 14 := .mul e712 e717

def b6027 : Ball := ⟨(98909239340003067205643270721197417234399127789433503/6277101735386680763835789423207666416102355444464034512896), (4488032854661262937976114066427131375319497690239499/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6027 : Certified box e6027 b6027 := .mul b6027 h712 h717 (by decide +kernel)

def e6028 : Expr 14 := .add e6026 e6027

def b6028 : Ball := ⟨(99138685147875555077758083506424666697799707301434009/3138550867693340381917894711603833208051177722232017256448), (2008944884525173342955079380405438131247174546806169/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6028 : Certified box e6028 b6028 := .add b6028 h6026 h6027 (by decide +kernel)

def e6029 : Expr 14 := .mul e101 e5986

def b6029 : Ball := ⟨(433203899298980556521561762327316795226654214684427951/6277101735386680763835789423207666416102355444464034512896), (10388700920736299988009339728210034576270095167988391/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6029 : Certified box e6029 b6029 := .mul b6029 h101 h5986 (by decide +kernel)

def e6030 : Expr 14 := .mul e86 e5994

def b6030 : Ball := ⟨(253444721293539704543898459220748034640033975677611177/3138550867693340381917894711603833208051177722232017256448), (1823375961271953502547319431267596700093227547361249/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6030 : Certified box e6030 b6030 := .mul b6030 h86 h5994 (by decide +kernel)

def e6031 : Expr 14 := .neg e6030

def b6031 : Ball := ⟨(-253444721293539704543898459220748034640033975677611177/3138550867693340381917894711603833208051177722232017256448), (1823375961271953502547319431267596700093227547361249/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6031 : Certified box e6031 b6031 := .neg b6031 h6030 (by decide +kernel)

def e6032 : Expr 14 := .add e6029 e6031

def b6032 : Ball := ⟨(-73685543288098852566235156114179274053413736670794403/6277101735386680763835789423207666416102355444464034512896), (1526509610251031686319582394934703909545415339418705/196159429230833773869868419475239575503198607639501078528)⟩

theorem h6032 : Certified box e6032 b6032 := .add b6032 h6029 h6031 (by decide +kernel)

def e6033 : Expr 14 := .mul e120 e6032

def b6033 : Ball := ⟨(-73761391489363411491319928841383723285805118377473431/6277101735386680763835789423207666416102355444464034512896), (49016920166334088452128488626231102726235609907366529/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6033 : Certified box e6033 b6033 := .mul b6033 h120 h6032 (by decide +kernel)

def e6034 : Expr 14 := .mul e717 e712

def b6034 : Ball := ⟨(98909239340003067205643270721197417234399127789433503/6277101735386680763835789423207666416102355444464034512896), (4488032854661262937976114066427131375319497690239499/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6034 : Certified box e6034 b6034 := .mul b6034 h717 h712 (by decide +kernel)

def e6035 : Expr 14 := .add e6033 e6034

def b6035 : Ball := ⟨(3143480981329956964290417734976711743574251176495009/784637716923335095479473677900958302012794430558004314112), (57992985875656614328080716759085365476874605287845527/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6035 : Certified box e6035 b6035 := .add b6035 h6033 h6034 (by decide +kernel)

def e6036 : Expr 14 := .add e6028 e6035

def b6036 : Ball := ⟨(111712609073195382934919754446331513672096712007414045/3138550867693340381917894711603833208051177722232017256448), (74064544951858001071721351802328870526852001662294879/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6036 : Certified box e6036 b6036 := .add b6036 h6028 h6035 (by decide +kernel)

def e6037 : Expr 14 := .mul e131 e6036

def b6037 : Ball := ⟨(15304627443027767462084006359147417373077249545015724165/3138550867693340381917894711603833208051177722232017256448), (5110607549589554169280607706046401618323242792076839583/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6037 : Certified box e6037 b6037 := .mul b6037 h131 h6036 (by decide +kernel)

def e6038 : Expr 14 := .add e6022 e6037

def b6038 : Ball := ⟨(45820700398441283151647002144928034124304840246816215793/6277101735386680763835789423207666416102355444464034512896), (377138422659143572636235285781330813009160020850319605/196159429230833773869868419475239575503198607639501078528)⟩

theorem h6038 : Certified box e6038 b6038 := .add b6038 h6022 h6037 (by decide +kernel)

def e6039 : Expr 14 := .mul e125 e655

def b6039 : Ball := ⟨(-14378937570350590378947598276960646544347125978195575195/6277101735386680763835789423207666416102355444464034512896), (740587049114372119311016259158312908363130041339711917/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6039 : Certified box e6039 b6039 := .mul b6039 h125 h655 (by decide +kernel)

def e6040 : Expr 14 := .mul e709 e66

def b6040 : Ball := ⟨(10916210211714681755362727709507885731406073441560260095/6277101735386680763835789423207666416102355444464034512896), (263667591068260855769012334087186662963837445929657619/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6040 : Certified box e6040 b6040 := .mul b6040 h709 h66 (by decide +kernel)

def e6041 : Expr 14 := .add e6039 e6040

def b6041 : Ball := ⟨(-865681839658977155896217641863190203235263134158828775/1569275433846670190958947355801916604025588861116008628224), (1795257413387415542387065595507059560218479825058342393/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6041 : Certified box e6041 b6041 := .add b6041 h6039 h6040 (by decide +kernel)

def e6042 : Expr 14 := .mul e66 e272

def b6042 : Ball := ⟨(5707429509948864003336071781837417734312234645566039623/6277101735386680763835789423207666416102355444464034512896), (459229645947164686627496848421879456221712252807494059/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6042 : Certified box e6042 b6042 := .mul b6042 h66 h272 (by decide +kernel)

def e6043 : Expr 14 := .add e1832 e6042

def b6043 : Ball := ⟨(-31701950851258876116130007977059737492115281440207209551/6277101735386680763835789423207666416102355444464034512896), (549329088839757770937644115095790570098087601627280953/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6043 : Certified box e6043 b6043 := .add b6043 h1832 h6042 (by decide +kernel)

def e6044 : Expr 14 := .mul e66 e316

def b6044 : Ball := ⟨(24890391883232381837240130585135503270228971443412182835/6277101735386680763835789423207666416102355444464034512896), (363633152219549557242747732398776547315021482525295125/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6044 : Certified box e6044 b6044 := .mul b6044 h66 h316 (by decide +kernel)

def e6045 : Expr 14 := .mul e66 e420

def b6045 : Ball := ⟨(-200946643293572385593413078953157598164052203161610947/6277101735386680763835789423207666416102355444464034512896), (27110040582202954592942741170023770180537088724710161/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6045 : Certified box e6045 b6045 := .mul b6045 h66 h420 (by decide +kernel)

def e6046 : Expr 14 := .add e3247 e6045

def b6046 : Ball := ⟨(139519914313303466840395045179789663924858140978437219/784637716923335095479473677900958302012794430558004314112), (122552232041656896349916352557361539195860969900118255/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6046 : Certified box e6046 b6046 := .add b6046 h3247 h6045 (by decide +kernel)

def e6047 : Expr 14 := .mul e66 e464

def b6047 : Ball := ⟨(-75393703698190742383092090902188449181657051553639495/392318858461667547739736838950479151006397215279002157056), (42444194170232797609844773466291630683626877288490319/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6047 : Certified box e6047 b6047 := .mul b6047 h66 h464 (by decide +kernel)

def e6048 : Expr 14 := .mul e66 e557

def b6048 : Ball := ⟨(11312578785598829398970459999241202541286476437747907471/392318858461667547739736838950479151006397215279002157056), (20663734473713290521945030352777223082820275102837546529/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6048 : Certified box e6048 b6048 := .mul b6048 h66 h557 (by decide +kernel)

def e6049 : Expr 14 := .add e4628 e6048

def b6049 : Ball := ⟨(-448864892856930556757337657921065322491419098451116694081/6277101735386680763835789423207666416102355444464034512896), (64800823453141412695062469845490487378165246862564167207/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6049 : Certified box e6049 b6049 := .add b6049 h4628 h6048 (by decide +kernel)

def e6050 : Expr 14 := .mul e66 e593

def b6050 : Ball := ⟨(-241531667395382098586937782678160627227590108242212624741/6277101735386680763835789423207666416102355444464034512896), (43157178928424163997008795070677005299249924677889199429/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6050 : Certified box e6050 b6050 := .mul b6050 h66 h593 (by decide +kernel)

def e6051 : Expr 14 := .mul e66 e709

def b6051 : Ball := ⟨(10916210211714681755362727709507885731406073441560260095/6277101735386680763835789423207666416102355444464034512896), (263667591068260855769012334087186662963837445929657619/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6051 : Certified box e6051 b6051 := .mul b6051 h66 h709 (by decide +kernel)

def e6052 : Expr 14 := .add e6039 e6051

def b6052 : Ball := ⟨(-865681839658977155896217641863190203235263134158828775/1569275433846670190958947355801916604025588861116008628224), (1795257413387415542387065595507059560218479825058342393/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6052 : Certified box e6052 b6052 := .add b6052 h6039 h6051 (by decide +kernel)

theorem model_identity : e133 = Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩) b133 := by
  rw [← model_identity]; exact h133

theorem gradient_identity_0 : e133.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_0_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_1 : e133.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_1_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_2 : e133.diff ⟨2, by decide⟩ = e284 := by with_unfolding_all rfl

theorem hessian_identity_2_0 : e284.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_1 : e284.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_2 : e284.diff ⟨2, by decide⟩ = e980 := by with_unfolding_all rfl

theorem hessian_identity_2_3 : e284.diff ⟨3, by decide⟩ = e1055 := by with_unfolding_all rfl

theorem hessian_identity_2_4 : e284.diff ⟨4, by decide⟩ = e1277 := by with_unfolding_all rfl

theorem hessian_identity_2_5 : e284.diff ⟨5, by decide⟩ = e1352 := by with_unfolding_all rfl

theorem hessian_identity_2_6 : e284.diff ⟨6, by decide⟩ = e1546 := by with_unfolding_all rfl

theorem hessian_identity_2_7 : e284.diff ⟨7, by decide⟩ = e1629 := by with_unfolding_all rfl

theorem hessian_identity_2_8 : e284.diff ⟨8, by decide⟩ = e282 := by with_unfolding_all rfl

theorem hessian_identity_2_9 : e284.diff ⟨9, by decide⟩ = e1632 := by with_unfolding_all rfl

theorem hessian_identity_2_10 : e284.diff ⟨10, by decide⟩ = e1831 := by with_unfolding_all rfl

theorem hessian_identity_2_11 : e284.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_12 : e284.diff ⟨12, by decide⟩ = e1834 := by with_unfolding_all rfl

theorem hessian_identity_2_13 : e284.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_3 : e133.diff ⟨3, by decide⟩ = e331 := by with_unfolding_all rfl

theorem hessian_identity_3_0 : e331.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_1 : e331.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_2 : e331.diff ⟨2, by decide⟩ = e1903 := by with_unfolding_all rfl

theorem hessian_identity_3_3 : e331.diff ⟨3, by decide⟩ = e1993 := by with_unfolding_all rfl

theorem hessian_identity_3_4 : e331.diff ⟨4, by decide⟩ = e2058 := by with_unfolding_all rfl

theorem hessian_identity_3_5 : e331.diff ⟨5, by decide⟩ = e2146 := by with_unfolding_all rfl

theorem hessian_identity_3_6 : e331.diff ⟨6, by decide⟩ = e2211 := by with_unfolding_all rfl

theorem hessian_identity_3_7 : e331.diff ⟨7, by decide⟩ = e2271 := by with_unfolding_all rfl

theorem hessian_identity_3_8 : e331.diff ⟨8, by decide⟩ = e329 := by with_unfolding_all rfl

theorem hessian_identity_3_9 : e331.diff ⟨9, by decide⟩ = e2272 := by with_unfolding_all rfl

theorem hessian_identity_3_10 : e331.diff ⟨10, by decide⟩ = e2337 := by with_unfolding_all rfl

theorem hessian_identity_3_11 : e331.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_12 : e331.diff ⟨12, by decide⟩ = e2338 := by with_unfolding_all rfl

theorem hessian_identity_3_13 : e331.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_4 : e133.diff ⟨4, by decide⟩ = e432 := by with_unfolding_all rfl

theorem hessian_identity_4_0 : e432.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_1 : e432.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_2 : e432.diff ⟨2, by decide⟩ = e2526 := by with_unfolding_all rfl

theorem hessian_identity_4_3 : e432.diff ⟨3, by decide⟩ = e2591 := by with_unfolding_all rfl

theorem hessian_identity_4_4 : e432.diff ⟨4, by decide⟩ = e2782 := by with_unfolding_all rfl

theorem hessian_identity_4_5 : e432.diff ⟨5, by decide⟩ = e2847 := by with_unfolding_all rfl

theorem hessian_identity_4_6 : e432.diff ⟨6, by decide⟩ = e3009 := by with_unfolding_all rfl

theorem hessian_identity_4_7 : e432.diff ⟨7, by decide⟩ = e3076 := by with_unfolding_all rfl

theorem hessian_identity_4_8 : e432.diff ⟨8, by decide⟩ = e430 := by with_unfolding_all rfl

theorem hessian_identity_4_9 : e432.diff ⟨9, by decide⟩ = e3079 := by with_unfolding_all rfl

theorem hessian_identity_4_10 : e432.diff ⟨10, by decide⟩ = e3246 := by with_unfolding_all rfl

theorem hessian_identity_4_11 : e432.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_12 : e432.diff ⟨12, by decide⟩ = e3249 := by with_unfolding_all rfl

theorem hessian_identity_4_13 : e432.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_5 : e133.diff ⟨5, by decide⟩ = e479 := by with_unfolding_all rfl

theorem hessian_identity_5_0 : e479.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_1 : e479.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_2 : e479.diff ⟨2, by decide⟩ = e3314 := by with_unfolding_all rfl

theorem hessian_identity_5_3 : e479.diff ⟨3, by decide⟩ = e3400 := by with_unfolding_all rfl

theorem hessian_identity_5_4 : e479.diff ⟨4, by decide⟩ = e3465 := by with_unfolding_all rfl

theorem hessian_identity_5_5 : e479.diff ⟨5, by decide⟩ = e3554 := by with_unfolding_all rfl

theorem hessian_identity_5_6 : e479.diff ⟨6, by decide⟩ = e3619 := by with_unfolding_all rfl

theorem hessian_identity_5_7 : e479.diff ⟨7, by decide⟩ = e3679 := by with_unfolding_all rfl

theorem hessian_identity_5_8 : e479.diff ⟨8, by decide⟩ = e477 := by with_unfolding_all rfl

theorem hessian_identity_5_9 : e479.diff ⟨9, by decide⟩ = e3680 := by with_unfolding_all rfl

theorem hessian_identity_5_10 : e479.diff ⟨10, by decide⟩ = e3745 := by with_unfolding_all rfl

theorem hessian_identity_5_11 : e479.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_12 : e479.diff ⟨12, by decide⟩ = e3746 := by with_unfolding_all rfl

theorem hessian_identity_5_13 : e479.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_6 : e133.diff ⟨6, by decide⟩ = e569 := by with_unfolding_all rfl

theorem hessian_identity_6_0 : e569.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_1 : e569.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_2 : e569.diff ⟨2, by decide⟩ = e3914 := by with_unfolding_all rfl

theorem hessian_identity_6_3 : e569.diff ⟨3, by decide⟩ = e3979 := by with_unfolding_all rfl

theorem hessian_identity_6_4 : e569.diff ⟨4, by decide⟩ = e4141 := by with_unfolding_all rfl

theorem hessian_identity_6_5 : e569.diff ⟨5, by decide⟩ = e4206 := by with_unfolding_all rfl

theorem hessian_identity_6_6 : e569.diff ⟨6, by decide⟩ = e4382 := by with_unfolding_all rfl

theorem hessian_identity_6_7 : e569.diff ⟨7, by decide⟩ = e4449 := by with_unfolding_all rfl

theorem hessian_identity_6_8 : e569.diff ⟨8, by decide⟩ = e567 := by with_unfolding_all rfl

theorem hessian_identity_6_9 : e569.diff ⟨9, by decide⟩ = e4452 := by with_unfolding_all rfl

theorem hessian_identity_6_10 : e569.diff ⟨10, by decide⟩ = e4627 := by with_unfolding_all rfl

theorem hessian_identity_6_11 : e569.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_12 : e569.diff ⟨12, by decide⟩ = e4630 := by with_unfolding_all rfl

theorem hessian_identity_6_13 : e569.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_7 : e133.diff ⟨7, by decide⟩ = e605 := by with_unfolding_all rfl

theorem hessian_identity_7_0 : e605.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_1 : e605.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_2 : e605.diff ⟨2, by decide⟩ = e4697 := by with_unfolding_all rfl

theorem hessian_identity_7_3 : e605.diff ⟨3, by decide⟩ = e4757 := by with_unfolding_all rfl

theorem hessian_identity_7_4 : e605.diff ⟨4, by decide⟩ = e4824 := by with_unfolding_all rfl

theorem hessian_identity_7_5 : e605.diff ⟨5, by decide⟩ = e4884 := by with_unfolding_all rfl

theorem hessian_identity_7_6 : e605.diff ⟨6, by decide⟩ = e4951 := by with_unfolding_all rfl

theorem hessian_identity_7_7 : e605.diff ⟨7, by decide⟩ = e5018 := by with_unfolding_all rfl

theorem hessian_identity_7_8 : e605.diff ⟨8, by decide⟩ = e603 := by with_unfolding_all rfl

theorem hessian_identity_7_9 : e605.diff ⟨9, by decide⟩ = e5019 := by with_unfolding_all rfl

theorem hessian_identity_7_10 : e605.diff ⟨10, by decide⟩ = e5086 := by with_unfolding_all rfl

theorem hessian_identity_7_11 : e605.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_12 : e605.diff ⟨12, by decide⟩ = e5087 := by with_unfolding_all rfl

theorem hessian_identity_7_13 : e605.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_8 : e133.diff ⟨8, by decide⟩ = e121 := by with_unfolding_all rfl

theorem hessian_identity_8_0 : e121.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_1 : e121.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_2 : e121.diff ⟨2, by decide⟩ = e282 := by with_unfolding_all rfl

theorem hessian_identity_8_3 : e121.diff ⟨3, by decide⟩ = e329 := by with_unfolding_all rfl

theorem hessian_identity_8_4 : e121.diff ⟨4, by decide⟩ = e430 := by with_unfolding_all rfl

theorem hessian_identity_8_5 : e121.diff ⟨5, by decide⟩ = e477 := by with_unfolding_all rfl

theorem hessian_identity_8_6 : e121.diff ⟨6, by decide⟩ = e567 := by with_unfolding_all rfl

theorem hessian_identity_8_7 : e121.diff ⟨7, by decide⟩ = e603 := by with_unfolding_all rfl

theorem hessian_identity_8_8 : e121.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_9 : e121.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_10 : e121.diff ⟨10, by decide⟩ = e719 := by with_unfolding_all rfl

theorem hessian_identity_8_11 : e121.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_12 : e121.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_13 : e121.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_9 : e133.diff ⟨9, by decide⟩ = e606 := by with_unfolding_all rfl

theorem hessian_identity_9_0 : e606.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_1 : e606.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_2 : e606.diff ⟨2, by decide⟩ = e5089 := by with_unfolding_all rfl

theorem hessian_identity_9_3 : e606.diff ⟨3, by decide⟩ = e5090 := by with_unfolding_all rfl

theorem hessian_identity_9_4 : e606.diff ⟨4, by decide⟩ = e5092 := by with_unfolding_all rfl

theorem hessian_identity_9_5 : e606.diff ⟨5, by decide⟩ = e5093 := by with_unfolding_all rfl

theorem hessian_identity_9_6 : e606.diff ⟨6, by decide⟩ = e5095 := by with_unfolding_all rfl

theorem hessian_identity_9_7 : e606.diff ⟨7, by decide⟩ = e5096 := by with_unfolding_all rfl

theorem hessian_identity_9_8 : e606.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_9 : e606.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_10 : e606.diff ⟨10, by decide⟩ = e5099 := by with_unfolding_all rfl

theorem hessian_identity_9_11 : e606.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_12 : e606.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_13 : e606.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_10 : e133.diff ⟨10, by decide⟩ = e721 := by with_unfolding_all rfl

theorem hessian_identity_10_0 : e721.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_1 : e721.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_2 : e721.diff ⟨2, by decide⟩ = e5275 := by with_unfolding_all rfl

theorem hessian_identity_10_3 : e721.diff ⟨3, by decide⟩ = e5340 := by with_unfolding_all rfl

theorem hessian_identity_10_4 : e721.diff ⟨4, by decide⟩ = e5507 := by with_unfolding_all rfl

theorem hessian_identity_10_5 : e721.diff ⟨5, by decide⟩ = e5572 := by with_unfolding_all rfl

theorem hessian_identity_10_6 : e721.diff ⟨6, by decide⟩ = e5741 := by with_unfolding_all rfl

theorem hessian_identity_10_7 : e721.diff ⟨7, by decide⟩ = e5808 := by with_unfolding_all rfl

theorem hessian_identity_10_8 : e721.diff ⟨8, by decide⟩ = e719 := by with_unfolding_all rfl

theorem hessian_identity_10_9 : e721.diff ⟨9, by decide⟩ = e5810 := by with_unfolding_all rfl

theorem hessian_identity_10_10 : e721.diff ⟨10, by decide⟩ = e6038 := by with_unfolding_all rfl

theorem hessian_identity_10_11 : e721.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_12 : e721.diff ⟨12, by decide⟩ = e6041 := by with_unfolding_all rfl

theorem hessian_identity_10_13 : e721.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_11 : e133.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_12 : e133.diff ⟨12, by decide⟩ = e722 := by with_unfolding_all rfl

theorem hessian_identity_12_0 : e722.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_1 : e722.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_2 : e722.diff ⟨2, by decide⟩ = e6043 := by with_unfolding_all rfl

theorem hessian_identity_12_3 : e722.diff ⟨3, by decide⟩ = e6044 := by with_unfolding_all rfl

theorem hessian_identity_12_4 : e722.diff ⟨4, by decide⟩ = e6046 := by with_unfolding_all rfl

theorem hessian_identity_12_5 : e722.diff ⟨5, by decide⟩ = e6047 := by with_unfolding_all rfl

theorem hessian_identity_12_6 : e722.diff ⟨6, by decide⟩ = e6049 := by with_unfolding_all rfl

theorem hessian_identity_12_7 : e722.diff ⟨7, by decide⟩ = e6050 := by with_unfolding_all rfl

theorem hessian_identity_12_8 : e722.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_9 : e722.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_10 : e722.diff ⟨10, by decide⟩ = e6052 := by with_unfolding_all rfl

theorem hessian_identity_12_11 : e722.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_12 : e722.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_13 : e722.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_13 : e133.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

def gradientBalls : Fin 14 → Ball := ![b16, b16, b284, b331, b432, b479, b569, b605, b121, b606, b721, b16, b722, b16]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h16
  · rw [gradient_identity_1]; exact h16
  · rw [gradient_identity_2]; exact h284
  · rw [gradient_identity_3]; exact h331
  · rw [gradient_identity_4]; exact h432
  · rw [gradient_identity_5]; exact h479
  · rw [gradient_identity_6]; exact h569
  · rw [gradient_identity_7]; exact h605
  · rw [gradient_identity_8]; exact h121
  · rw [gradient_identity_9]; exact h606
  · rw [gradient_identity_10]; exact h721
  · rw [gradient_identity_11]; exact h16
  · rw [gradient_identity_12]; exact h722
  · rw [gradient_identity_13]; exact h16

def hessianBalls : Fin 14 → Fin 14 → Ball := ![![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b980, b1055, b1277, b1352, b1546, b1629, b282, b1632, b1831, b16, b1834, b16],
  ![b16, b16, b1903, b1993, b2058, b2146, b2211, b2271, b329, b2272, b2337, b16, b2338, b16],
  ![b16, b16, b2526, b2591, b2782, b2847, b3009, b3076, b430, b3079, b3246, b16, b3249, b16],
  ![b16, b16, b3314, b3400, b3465, b3554, b3619, b3679, b477, b3680, b3745, b16, b3746, b16],
  ![b16, b16, b3914, b3979, b4141, b4206, b4382, b4449, b567, b4452, b4627, b16, b4630, b16],
  ![b16, b16, b4697, b4757, b4824, b4884, b4951, b5018, b603, b5019, b5086, b16, b5087, b16],
  ![b16, b16, b282, b329, b430, b477, b567, b603, b16, b16, b719, b16, b16, b16],
  ![b16, b16, b5089, b5090, b5092, b5093, b5095, b5096, b16, b16, b5099, b16, b16, b16],
  ![b16, b16, b5275, b5340, b5507, b5572, b5741, b5808, b719, b5810, b6038, b16, b6041, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b6043, b6044, b6046, b6047, b6049, b6050, b16, b16, b6052, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16]]

theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩).diff j).diff k) (hessianBalls j k) := by
  rw [← model_identity]
  intro j k
  fin_cases j <;> fin_cases k
  · rw [gradient_identity_0, hessian_identity_0_0]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_1]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_2]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_3]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_4]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_5]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_6]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_7]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_8]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_9]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_10]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_11]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_12]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_13]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_0]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_1]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_2]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_3]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_4]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_5]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_6]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_7]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_8]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_9]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_10]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_11]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_12]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_13]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_0]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_1]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_2]; exact h980
  · rw [gradient_identity_2, hessian_identity_2_3]; exact h1055
  · rw [gradient_identity_2, hessian_identity_2_4]; exact h1277
  · rw [gradient_identity_2, hessian_identity_2_5]; exact h1352
  · rw [gradient_identity_2, hessian_identity_2_6]; exact h1546
  · rw [gradient_identity_2, hessian_identity_2_7]; exact h1629
  · rw [gradient_identity_2, hessian_identity_2_8]; exact h282
  · rw [gradient_identity_2, hessian_identity_2_9]; exact h1632
  · rw [gradient_identity_2, hessian_identity_2_10]; exact h1831
  · rw [gradient_identity_2, hessian_identity_2_11]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_12]; exact h1834
  · rw [gradient_identity_2, hessian_identity_2_13]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_0]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_1]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_2]; exact h1903
  · rw [gradient_identity_3, hessian_identity_3_3]; exact h1993
  · rw [gradient_identity_3, hessian_identity_3_4]; exact h2058
  · rw [gradient_identity_3, hessian_identity_3_5]; exact h2146
  · rw [gradient_identity_3, hessian_identity_3_6]; exact h2211
  · rw [gradient_identity_3, hessian_identity_3_7]; exact h2271
  · rw [gradient_identity_3, hessian_identity_3_8]; exact h329
  · rw [gradient_identity_3, hessian_identity_3_9]; exact h2272
  · rw [gradient_identity_3, hessian_identity_3_10]; exact h2337
  · rw [gradient_identity_3, hessian_identity_3_11]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_12]; exact h2338
  · rw [gradient_identity_3, hessian_identity_3_13]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_0]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_1]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_2]; exact h2526
  · rw [gradient_identity_4, hessian_identity_4_3]; exact h2591
  · rw [gradient_identity_4, hessian_identity_4_4]; exact h2782
  · rw [gradient_identity_4, hessian_identity_4_5]; exact h2847
  · rw [gradient_identity_4, hessian_identity_4_6]; exact h3009
  · rw [gradient_identity_4, hessian_identity_4_7]; exact h3076
  · rw [gradient_identity_4, hessian_identity_4_8]; exact h430
  · rw [gradient_identity_4, hessian_identity_4_9]; exact h3079
  · rw [gradient_identity_4, hessian_identity_4_10]; exact h3246
  · rw [gradient_identity_4, hessian_identity_4_11]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_12]; exact h3249
  · rw [gradient_identity_4, hessian_identity_4_13]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_0]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_1]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_2]; exact h3314
  · rw [gradient_identity_5, hessian_identity_5_3]; exact h3400
  · rw [gradient_identity_5, hessian_identity_5_4]; exact h3465
  · rw [gradient_identity_5, hessian_identity_5_5]; exact h3554
  · rw [gradient_identity_5, hessian_identity_5_6]; exact h3619
  · rw [gradient_identity_5, hessian_identity_5_7]; exact h3679
  · rw [gradient_identity_5, hessian_identity_5_8]; exact h477
  · rw [gradient_identity_5, hessian_identity_5_9]; exact h3680
  · rw [gradient_identity_5, hessian_identity_5_10]; exact h3745
  · rw [gradient_identity_5, hessian_identity_5_11]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_12]; exact h3746
  · rw [gradient_identity_5, hessian_identity_5_13]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_0]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_1]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_2]; exact h3914
  · rw [gradient_identity_6, hessian_identity_6_3]; exact h3979
  · rw [gradient_identity_6, hessian_identity_6_4]; exact h4141
  · rw [gradient_identity_6, hessian_identity_6_5]; exact h4206
  · rw [gradient_identity_6, hessian_identity_6_6]; exact h4382
  · rw [gradient_identity_6, hessian_identity_6_7]; exact h4449
  · rw [gradient_identity_6, hessian_identity_6_8]; exact h567
  · rw [gradient_identity_6, hessian_identity_6_9]; exact h4452
  · rw [gradient_identity_6, hessian_identity_6_10]; exact h4627
  · rw [gradient_identity_6, hessian_identity_6_11]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_12]; exact h4630
  · rw [gradient_identity_6, hessian_identity_6_13]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_0]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_1]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_2]; exact h4697
  · rw [gradient_identity_7, hessian_identity_7_3]; exact h4757
  · rw [gradient_identity_7, hessian_identity_7_4]; exact h4824
  · rw [gradient_identity_7, hessian_identity_7_5]; exact h4884
  · rw [gradient_identity_7, hessian_identity_7_6]; exact h4951
  · rw [gradient_identity_7, hessian_identity_7_7]; exact h5018
  · rw [gradient_identity_7, hessian_identity_7_8]; exact h603
  · rw [gradient_identity_7, hessian_identity_7_9]; exact h5019
  · rw [gradient_identity_7, hessian_identity_7_10]; exact h5086
  · rw [gradient_identity_7, hessian_identity_7_11]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_12]; exact h5087
  · rw [gradient_identity_7, hessian_identity_7_13]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_0]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_1]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_2]; exact h282
  · rw [gradient_identity_8, hessian_identity_8_3]; exact h329
  · rw [gradient_identity_8, hessian_identity_8_4]; exact h430
  · rw [gradient_identity_8, hessian_identity_8_5]; exact h477
  · rw [gradient_identity_8, hessian_identity_8_6]; exact h567
  · rw [gradient_identity_8, hessian_identity_8_7]; exact h603
  · rw [gradient_identity_8, hessian_identity_8_8]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_9]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_10]; exact h719
  · rw [gradient_identity_8, hessian_identity_8_11]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_12]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_13]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_0]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_1]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_2]; exact h5089
  · rw [gradient_identity_9, hessian_identity_9_3]; exact h5090
  · rw [gradient_identity_9, hessian_identity_9_4]; exact h5092
  · rw [gradient_identity_9, hessian_identity_9_5]; exact h5093
  · rw [gradient_identity_9, hessian_identity_9_6]; exact h5095
  · rw [gradient_identity_9, hessian_identity_9_7]; exact h5096
  · rw [gradient_identity_9, hessian_identity_9_8]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_9]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_10]; exact h5099
  · rw [gradient_identity_9, hessian_identity_9_11]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_12]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_13]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_0]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_1]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_2]; exact h5275
  · rw [gradient_identity_10, hessian_identity_10_3]; exact h5340
  · rw [gradient_identity_10, hessian_identity_10_4]; exact h5507
  · rw [gradient_identity_10, hessian_identity_10_5]; exact h5572
  · rw [gradient_identity_10, hessian_identity_10_6]; exact h5741
  · rw [gradient_identity_10, hessian_identity_10_7]; exact h5808
  · rw [gradient_identity_10, hessian_identity_10_8]; exact h719
  · rw [gradient_identity_10, hessian_identity_10_9]; exact h5810
  · rw [gradient_identity_10, hessian_identity_10_10]; exact h6038
  · rw [gradient_identity_10, hessian_identity_10_11]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_12]; exact h6041
  · rw [gradient_identity_10, hessian_identity_10_13]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_0]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_1]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_2]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_3]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_4]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_5]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_6]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_7]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_8]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_9]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_10]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_11]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_12]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_13]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_0]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_1]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_2]; exact h6043
  · rw [gradient_identity_12, hessian_identity_12_3]; exact h6044
  · rw [gradient_identity_12, hessian_identity_12_4]; exact h6046
  · rw [gradient_identity_12, hessian_identity_12_5]; exact h6047
  · rw [gradient_identity_12, hessian_identity_12_6]; exact h6049
  · rw [gradient_identity_12, hessian_identity_12_7]; exact h6050
  · rw [gradient_identity_12, hessian_identity_12_8]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_9]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_10]; exact h6052
  · rw [gradient_identity_12, hessian_identity_12_11]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_12]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_13]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_0]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_1]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_2]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_3]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_4]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_5]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_6]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_7]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_8]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_9]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_10]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_11]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_12]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_13]; exact h16

#print axioms optical_enclosure

end Risley.P2SevenS000A0Box
