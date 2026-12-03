import Risley.P2SevenS000A1BoxPart002

namespace Risley.P2SevenS000A1Box

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

def b5996 : Ball := ⟨(-3144367009328662268682695065884820220261460086388297125/6277101735386680763835789423207666416102355444464034512896), (6537491877403994997789399264890880948878505139060817/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h5996 : Certified box e5996 b5996 := .mul b5996 h115 h5995 (by decide +kernel)

def e5997 : Expr 14 := .mul e698 e687

def b5997 : Ball := ⟨(395204420090341843808417513901453670521896242820265/3138550867693340381917894711603833208051177722232017256448), (27881369523750262746700149486560259182522265572493/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h5997 : Certified box e5997 b5997 := .mul b5997 h698 h687 (by decide +kernel)

def e5998 : Expr 14 := .add e5996 e5997

def b5998 : Ball := ⟨(-3143576600488481584995078230857017312920416293902656595/6277101735386680763835789423207666416102355444464034512896), (6593254616451495523282799563864001467243549670205803/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h5998 : Certified box e5998 b5998 := .add b5998 h5996 h5997 (by decide +kernel)

def e5999 : Expr 14 := .add e5981 e5998

def b5999 : Ball := ⟨(-4274050672479224341467334559665605139261362142116588901/6277101735386680763835789423207666416102355444464034512896), (9517411112440300202505647607261245920705963061440003/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h5999 : Certified box e5999 b5999 := .add b5999 h5981 h5998 (by decide +kernel)

def e6000 : Expr 14 := .mul e172 e5999

def b6000 : Ball := ⟨(1537799489466038413467782996659950769403555458076808005/6277101735386680763835789423207666416102355444464034512896), (5033845218737398825259250509125249579052792529073029/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6000 : Certified box e6000 b6000 := .mul b6000 h172 h5999 (by decide +kernel)

def e6001 : Expr 14 := .mul e700 e1789

def b6001 : Ball := ⟨(8885917370552391370530483325820564337038916820597943/6277101735386680763835789423207666416102355444464034512896), (308250835779976403009504250745758509102763551330417/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6001 : Certified box e6001 b6001 := .mul b6001 h700 h1789 (by decide +kernel)

def e6002 : Expr 14 := .add e6000 e6001

def b6002 : Ball := ⟨(386671351709147701209578369996442833435148593724351487/1569275433846670190958947355801916604025588861116008628224), (2671048027258687614134377379935504044077778040201723/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6002 : Certified box e6002 b6002 := .add b6002 h6000 h6001 (by decide +kernel)

def e6003 : Expr 14 := .mul e122 e6002

def b6003 : Ball := ⟨(2579103461917096582146601594297662863402143037456049995/6277101735386680763835789423207666416102355444464034512896), (10124980074704134798038922719662667551846706589048723/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6003 : Certified box e6003 b6003 := .mul b6003 h122 h6002 (by decide +kernel)

def e6004 : Expr 14 := .mul e701 e705

def b6004 : Ball := ⟨(-2604616994374947708382057228125115392187950374510905/3138550867693340381917894711603833208051177722232017256448), (22678458001507163865337987644405739206270442616863/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6004 : Certified box e6004 b6004 := .mul b6004 h701 h705 (by decide +kernel)

def e6005 : Expr 14 := .add e6003 e6004

def b6005 : Ball := ⟨(2573894227928346686729837479841412632617767136707028185/6277101735386680763835789423207666416102355444464034512896), (10306407738716192108961626620817913465496870129983627/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6005 : Certified box e6005 b6005 := .add b6005 h6003 h6004 (by decide +kernel)

def e6006 : Expr 14 := .mul e97 e5992

def b6006 : Ball := ⟨(-3156265751829728831044110704205073721611617634287779695/6277101735386680763835789423207666416102355444464034512896), (1441611137431814927507060416146374284060714594774545/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6006 : Certified box e6006 b6006 := .mul b6006 h97 h5992 (by decide +kernel)

def e6007 : Expr 14 := .mul e695 e676

def b6007 : Ball := ⟨(605476265345797216997125207062491233869397331816791/3138550867693340381917894711603833208051177722232017256448), (66846920513959173089432713153434641766855649370863/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6007 : Certified box e6007 b6007 := .mul b6007 h695 h676 (by decide +kernel)

def e6008 : Expr 14 := .add e6006 e6007

def b6008 : Ball := ⟨(-3155054799299037236610116453790948739143878839624146113/6277101735386680763835789423207666416102355444464034512896), (5833291470241218883117674377738931778009714028469043/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6008 : Certified box e6008 b6008 := .add b6008 h6006 h6007 (by decide +kernel)

def e6009 : Expr 14 := .mul e108 e5959

def b6009 : Ball := ⟨(-70258734701229522856271103371106203199771488215258737/392318858461667547739736838950479151006397215279002157056), (1209370462409760665109789533162324427873740838399295/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6009 : Certified box e6009 b6009 := .mul b6009 h108 h5959 (by decide +kernel)

def e6010 : Expr 14 := .mul e676 e695

def b6010 : Ball := ⟨(605476265345797216997125207062491233869397331816791/3138550867693340381917894711603833208051177722232017256448), (66846920513959173089432713153434641766855649370863/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6010 : Certified box e6010 b6010 := .mul b6010 h676 h695 (by decide +kernel)

def e6011 : Expr 14 := .add e6009 e6010

def b6011 : Ball := ⟨(-561464401344490385633171701761787134364302508390253105/3138550867693340381917894711603833208051177722232017256448), (2485587845333480503309011779478083497514337326169453/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6011 : Certified box e6011 b6011 := .add b6011 h6009 h6010 (by decide +kernel)

def e6012 : Expr 14 := .add e6008 e6011

def b6012 : Ball := ⟨(-4277983601988018007876459857314523007872483856404652323/6277101735386680763835789423207666416102355444464034512896), (259964978611709355825833942413031727360126604832453/196159429230833773869868419475239575503198607639501078528)⟩

theorem h6012 : Certified box e6012 b6012 := .add b6012 h6008 h6011 (by decide +kernel)

def e6013 : Expr 14 := .mul e124 e6012

def b6013 : Ball := ⟨(-2566073075549388359725533054036031865922982992920148221/6277101735386680763835789423207666416102355444464034512896), (3166027291135408283117807139157091123490265657598529/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6013 : Certified box e6013 b6013 := .mul b6013 h124 h6012 (by decide +kernel)

def e6014 : Expr 14 := .mul e705 e701

def b6014 : Ball := ⟨(-2604616994374947708382057228125115392187950374510905/3138550867693340381917894711603833208051177722232017256448), (22678458001507163865337987644405739206270442616863/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6014 : Certified box e6014 b6014 := .mul b6014 h705 h701 (by decide +kernel)

def e6015 : Expr 14 := .add e6013 e6014

def b6015 : Ball := ⟨(-2571282309538138255142297168492282096707358893669170031/6277101735386680763835789423207666416102355444464034512896), (3256741123141436938579159089734714080315347428065981/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6015 : Certified box e6015 b6015 := .add b6015 h6013 h6014 (by decide +kernel)

def e6016 : Expr 14 := .add e6005 e6015

def b6016 : Ball := ⟨(1305959195104215793770155674565267955204121518929077/3138550867693340381917894711603833208051177722232017256448), (16819889984999065986119944800287341626127564986115589/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6016 : Certified box e6016 b6016 := .add b6016 h6005 h6015 (by decide +kernel)

def e6017 : Expr 14 := .mul e129 e6016

def b6017 : Ball := ⟨(-152382098934019912342925397433837737010851259196075/98079714615416886934934209737619787751599303819750539264), (63236337488501209388111775086524953725955833165683179/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6017 : Certified box e6017 b6017 := .mul b6017 h129 h6016 (by decide +kernel)

def e6018 : Expr 14 := .mul e707 e682

def b6018 : Ball := ⟨(-150152726789712585289123276326467781005933245677653347/1569275433846670190958947355801916604025588861116008628224), (4050620354698345020933858496138557797552647956514735/392318858461667547739736838950479151006397215279002157056)⟩

theorem h6018 : Certified box e6018 b6018 := .mul b6018 h707 h682 (by decide +kernel)

def e6019 : Expr 14 := .add e6017 e6018

def b6019 : Ball := ⟨(-152590840372656903886610082685409184798106865824790547/1569275433846670190958947355801916604025588861116008628224), (128046263163674729723053511024741878486798200469918939/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6019 : Certified box e6019 b6019 := .add b6019 h6017 h6018 (by decide +kernel)

def e6020 : Expr 14 := .add e5974 e6019

def b6020 : Ball := ⟨(-1536372649772577635454804966922902878112404190041151837/1569275433846670190958947355801916604025588861116008628224), (192579373917303131262365688887607717539439995237484163/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6020 : Certified box e6020 b6020 := .add b6020 h5974 h6019 (by decide +kernel)

def e6021 : Expr 14 := .mul e181 e5995

def b6021 : Ball := ⟨(472321867467271381791825801225826049306064662558262845/1569275433846670190958947355801916604025588861116008628224), (1583139934480449206160768317547731076385161251022571/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6021 : Certified box e6021 b6021 := .mul b6021 h181 h5995 (by decide +kernel)

def e6022 : Expr 14 := .mul e698 e1814

def b6022 : Ball := ⟨(12869267165794779896667972154740374520635188777715935/6277101735386680763835789423207666416102355444464034512896), (80317344499891619179182344998380307189196301746463/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6022 : Certified box e6022 b6022 := .mul b6022 h698 h1814 (by decide +kernel)

def e6023 : Expr 14 := .add e6021 e6022

def b6023 : Ball := ⟨(1902156737034880307063971177058044571744893839010767315/6277101735386680763835789423207666416102355444464034512896), (1743774623480232444519133007544491690763553854515497/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6023 : Certified box e6023 b6023 := .add b6023 h6021 h6022 (by decide +kernel)

def e6024 : Expr 14 := .mul e119 e6023

def b6024 : Ball := ⟨(-110573901902750800309942194489322059371898349678412843/6277101735386680763835789423207666416102355444464034512896), (374324981940450011804020079159992929267612356743389/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6024 : Certified box e6024 b6024 := .mul b6024 h119 h6023 (by decide +kernel)

def e6025 : Expr 14 := .mul e710 e715

def b6025 : Ball := ⟨(-55159133221027369118046357293869239670559059782970611/3138550867693340381917894711603833208051177722232017256448), (179837390555454554610654845235041333442499967457891/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6025 : Certified box e6025 b6025 := .mul b6025 h710 h715 (by decide +kernel)

def e6026 : Expr 14 := .add e6024 e6025

def b6026 : Ball := ⟨(-220892168344805538546034909077060538713016469244354065/6277101735386680763835789423207666416102355444464034512896), (733999763051359121025329769630075596152612291659171/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6026 : Certified box e6026 b6026 := .add b6026 h6024 h6025 (by decide +kernel)

def e6027 : Expr 14 := .mul e101 e5984

def b6027 : Ball := ⟨(83880463878933397016145054138565516467867529673194121/3138550867693340381917894711603833208051177722232017256448), (1090063430360494216380874558587939387291186895483405/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6027 : Certified box e6027 b6027 := .mul b6027 h101 h5984 (by decide +kernel)

def e6028 : Expr 14 := .mul e86 e5992

def b6028 : Ball := ⟨(-21841859953361112734260479604926363154970555211913505/1569275433846670190958947355801916604025588861116008628224), (298122936157934991661505763869912009563545310245247/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6028 : Certified box e6028 b6028 := .mul b6028 h86 h5992 (by decide +kernel)

def e6029 : Expr 14 := .neg e6028

def b6029 : Ball := ⟨(21841859953361112734260479604926363154970555211913505/1569275433846670190958947355801916604025588861116008628224), (298122936157934991661505763869912009563545310245247/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6029 : Certified box e6029 b6029 := .neg b6029 h6028 (by decide +kernel)

def e6030 : Expr 14 := .add e6027 e6029

def b6030 : Ball := ⟨(127564183785655622484666013348418242777808640097021131/3138550867693340381917894711603833208051177722232017256448), (9018630379041888722708502232573427107893040474112487/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6030 : Certified box e6030 b6030 := .add b6030 h6027 h6029 (by decide +kernel)

def e6031 : Expr 14 := .mul e120 e6030

def b6031 : Ball := ⟨(63890131807199074663729327007743080346714195503729787/1569275433846670190958947355801916604025588861116008628224), (9044440640418884195808920775776663731902610476172539/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6031 : Certified box e6031 b6031 := .mul b6031 h120 h6030 (by decide +kernel)

def e6032 : Expr 14 := .mul e715 e710

def b6032 : Ball := ⟨(-55159133221027369118046357293869239670559059782970611/3138550867693340381917894711603833208051177722232017256448), (179837390555454554610654845235041333442499967457891/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6032 : Certified box e6032 b6032 := .mul b6032 h715 h710 (by decide +kernel)

def e6033 : Expr 14 := .add e6031 e6032

def b6033 : Ball := ⟨(72621130393370780209412296721616921022869331224488963/3138550867693340381917894711603833208051177722232017256448), (10483139764862520632694159537656994399442610215835667/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6033 : Certified box e6033 b6033 := .add b6033 h6031 h6032 (by decide +kernel)

def e6034 : Expr 14 := .add e6026 e6033

def b6034 : Ball := ⟨(-75649907558063978127210315633826696667277806795376139/6277101735386680763835789423207666416102355444464034512896), (13419138817067957116795478616177296784053059382472351/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6034 : Certified box e6034 b6034 := .add b6034 h6026 h6033 (by decide +kernel)

def e6035 : Expr 14 := .mul e131 e6034

def b6035 : Ball := ⟨(-10364037335454765003427813241834257443417059530966531043/6277101735386680763835789423207666416102355444464034512896), (930344639766046554405991009489395328889050925971587105/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6035 : Certified box e6035 b6035 := .mul b6035 h131 h6034 (by decide +kernel)

def e6036 : Expr 14 := .add e6020 e6035

def b6036 : Ball := ⟨(-16509527934545075545247033109525868955866676291131138391/6277101735386680763835789423207666416102355444464034512896), (280731003420837421417089174594250761607122730302267817/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6036 : Certified box e6036 b6036 := .add b6036 h6020 h6035 (by decide +kernel)

def e6037 : Expr 14 := .mul e125 e653

def b6037 : Ball := ⟨(-586082512930438595846403820558992986134449988312795803/3138550867693340381917894711603833208051177722232017256448), (150511488210047086645476797863507556676744009812552383/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6037 : Certified box e6037 b6037 := .mul b6037 h125 h653 (by decide +kernel)

def e6038 : Expr 14 := .mul e707 e66

def b6038 : Ball := ⟨(-2025907010172817924655740508289165901445100614811192477/6277101735386680763835789423207666416102355444464034512896), (208278661159370283246195456867421639639609060229547513/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6038 : Certified box e6038 b6038 := .mul b6038 h707 h66 (by decide +kernel)

def e6039 : Expr 14 := .add e6037 e6038

def b6039 : Ball := ⟨(-3198072036033695116348548149407151873714000591436784083/6277101735386680763835789423207666416102355444464034512896), (44848768671177171236459031841366149539544133755262487/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6039 : Certified box e6039 b6039 := .add b6039 h6037 h6038 (by decide +kernel)

def e6040 : Expr 14 := .mul e66 e270

def b6040 : Ball := ⟨(-109749422753873005902044518189102453887497724571411951/6277101735386680763835789423207666416102355444464034512896), (23482691700134491379791484851854532681668758859849563/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6040 : Certified box e6040 b6040 := .mul b6040 h66 h270 (by decide +kernel)

def e6041 : Expr 14 := .add e1830 e6040

def b6041 : Ball := ⟨(-84271425098514551061233445581729935663351483357630053/6277101735386680763835789423207666416102355444464034512896), (7414628037205023355354135018430749004619259144049525/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6041 : Certified box e6041 b6041 := .add b6041 h1830 h6040 (by decide +kernel)

def e6042 : Expr 14 := .mul e66 e314

def b6042 : Ball := ⟨(265973663326406327104928948587810071183624731352179619/3138550867693340381917894711603833208051177722232017256448), (75798148277794725343103272335678261092961550942357459/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6042 : Certified box e6042 b6042 := .mul b6042 h66 h314 (by decide +kernel)

def e6043 : Expr 14 := .mul e66 e418

def b6043 : Ball := ⟨(-128151863446625524343238924653669897086808034742243293/3138550867693340381917894711603833208051177722232017256448), (21227331838093193286626349830068926545909259251763895/3138550867693340381917894711603833208051177722232017256448)⟩

theorem h6043 : Certified box e6043 b6043 := .mul b6043 h66 h418 (by decide +kernel)

def e6044 : Expr 14 := .add e3245 e6043

def b6044 : Ball := ⟨(-196803589316304753710405142895828776294374927680876553/6277101735386680763835789423207666416102355444464034512896), (113779058133099721759459888409098879044203955431016757/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6044 : Certified box e6044 b6044 := .add b6044 h3245 h6043 (by decide +kernel)

def e6045 : Expr 14 := .mul e66 e462

def b6045 : Ball := ⟨(170579732536265945434735243675093809421389672866946385/1569275433846670190958947355801916604025588861116008628224), (23862407395355582023657866975461038482635330666102773/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6045 : Certified box e6045 b6045 := .mul b6045 h66 h462 (by decide +kernel)

def e6046 : Expr 14 := .mul e66 e555

def b6046 : Ball := ⟨(-3923513067525827431082349443756949306588612195950398251/6277101735386680763835789423207666416102355444464034512896), (518674986533277362118093263672015894604365415622326943/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6046 : Certified box e6046 b6046 := .mul b6046 h66 h555 (by decide +kernel)

def e6047 : Expr 14 := .add e4626 e6046

def b6047 : Ball := ⟨(-676015837988389511134044517277740799850843903545191647/6277101735386680763835789423207666416102355444464034512896), (19777072817758483913732816532598006234175628913610669403/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6047 : Certified box e6047 b6047 := .add b6047 h4626 h6046 (by decide +kernel)

def e6048 : Expr 14 := .mul e66 e591

def b6048 : Ball := ⟨(-2072962465766635001403642692119816705419514043477671691/3138550867693340381917894711603833208051177722232017256448), (3808852727149824180135072752216449387865961726446202417/1569275433846670190958947355801916604025588861116008628224)⟩

theorem h6048 : Certified box e6048 b6048 := .mul b6048 h66 h591 (by decide +kernel)

def e6049 : Expr 14 := .mul e66 e707

def b6049 : Ball := ⟨(-2025907010172817924655740508289165901445100614811192477/6277101735386680763835789423207666416102355444464034512896), (208278661159370283246195456867421639639609060229547513/6277101735386680763835789423207666416102355444464034512896)⟩

theorem h6049 : Certified box e6049 b6049 := .mul b6049 h66 h707 (by decide +kernel)

def e6050 : Expr 14 := .add e6037 e6049

def b6050 : Ball := ⟨(-3198072036033695116348548149407151873714000591436784083/6277101735386680763835789423207666416102355444464034512896), (44848768671177171236459031841366149539544133755262487/784637716923335095479473677900958302012794430558004314112)⟩

theorem h6050 : Certified box e6050 b6050 := .add b6050 h6037 h6049 (by decide +kernel)

theorem model_identity : e133 = Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩) b133 := by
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

theorem gradient_identity_2 : e133.diff ⟨2, by decide⟩ = e282 := by with_unfolding_all rfl

theorem hessian_identity_2_0 : e282.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_1 : e282.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_2 : e282.diff ⟨2, by decide⟩ = e978 := by with_unfolding_all rfl

theorem hessian_identity_2_3 : e282.diff ⟨3, by decide⟩ = e1053 := by with_unfolding_all rfl

theorem hessian_identity_2_4 : e282.diff ⟨4, by decide⟩ = e1275 := by with_unfolding_all rfl

theorem hessian_identity_2_5 : e282.diff ⟨5, by decide⟩ = e1350 := by with_unfolding_all rfl

theorem hessian_identity_2_6 : e282.diff ⟨6, by decide⟩ = e1544 := by with_unfolding_all rfl

theorem hessian_identity_2_7 : e282.diff ⟨7, by decide⟩ = e1627 := by with_unfolding_all rfl

theorem hessian_identity_2_8 : e282.diff ⟨8, by decide⟩ = e280 := by with_unfolding_all rfl

theorem hessian_identity_2_9 : e282.diff ⟨9, by decide⟩ = e1630 := by with_unfolding_all rfl

theorem hessian_identity_2_10 : e282.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_11 : e282.diff ⟨11, by decide⟩ = e1829 := by with_unfolding_all rfl

theorem hessian_identity_2_12 : e282.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_2_13 : e282.diff ⟨13, by decide⟩ = e1832 := by with_unfolding_all rfl

theorem gradient_identity_3 : e133.diff ⟨3, by decide⟩ = e329 := by with_unfolding_all rfl

theorem hessian_identity_3_0 : e329.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_1 : e329.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_2 : e329.diff ⟨2, by decide⟩ = e1901 := by with_unfolding_all rfl

theorem hessian_identity_3_3 : e329.diff ⟨3, by decide⟩ = e1991 := by with_unfolding_all rfl

theorem hessian_identity_3_4 : e329.diff ⟨4, by decide⟩ = e2056 := by with_unfolding_all rfl

theorem hessian_identity_3_5 : e329.diff ⟨5, by decide⟩ = e2144 := by with_unfolding_all rfl

theorem hessian_identity_3_6 : e329.diff ⟨6, by decide⟩ = e2209 := by with_unfolding_all rfl

theorem hessian_identity_3_7 : e329.diff ⟨7, by decide⟩ = e2269 := by with_unfolding_all rfl

theorem hessian_identity_3_8 : e329.diff ⟨8, by decide⟩ = e327 := by with_unfolding_all rfl

theorem hessian_identity_3_9 : e329.diff ⟨9, by decide⟩ = e2270 := by with_unfolding_all rfl

theorem hessian_identity_3_10 : e329.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_11 : e329.diff ⟨11, by decide⟩ = e2335 := by with_unfolding_all rfl

theorem hessian_identity_3_12 : e329.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_3_13 : e329.diff ⟨13, by decide⟩ = e2336 := by with_unfolding_all rfl

theorem gradient_identity_4 : e133.diff ⟨4, by decide⟩ = e430 := by with_unfolding_all rfl

theorem hessian_identity_4_0 : e430.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_1 : e430.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_2 : e430.diff ⟨2, by decide⟩ = e2525 := by with_unfolding_all rfl

theorem hessian_identity_4_3 : e430.diff ⟨3, by decide⟩ = e2590 := by with_unfolding_all rfl

theorem hessian_identity_4_4 : e430.diff ⟨4, by decide⟩ = e2780 := by with_unfolding_all rfl

theorem hessian_identity_4_5 : e430.diff ⟨5, by decide⟩ = e2845 := by with_unfolding_all rfl

theorem hessian_identity_4_6 : e430.diff ⟨6, by decide⟩ = e3007 := by with_unfolding_all rfl

theorem hessian_identity_4_7 : e430.diff ⟨7, by decide⟩ = e3074 := by with_unfolding_all rfl

theorem hessian_identity_4_8 : e430.diff ⟨8, by decide⟩ = e428 := by with_unfolding_all rfl

theorem hessian_identity_4_9 : e430.diff ⟨9, by decide⟩ = e3077 := by with_unfolding_all rfl

theorem hessian_identity_4_10 : e430.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_11 : e430.diff ⟨11, by decide⟩ = e3244 := by with_unfolding_all rfl

theorem hessian_identity_4_12 : e430.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_4_13 : e430.diff ⟨13, by decide⟩ = e3247 := by with_unfolding_all rfl

theorem gradient_identity_5 : e133.diff ⟨5, by decide⟩ = e477 := by with_unfolding_all rfl

theorem hessian_identity_5_0 : e477.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_1 : e477.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_2 : e477.diff ⟨2, by decide⟩ = e3313 := by with_unfolding_all rfl

theorem hessian_identity_5_3 : e477.diff ⟨3, by decide⟩ = e3399 := by with_unfolding_all rfl

theorem hessian_identity_5_4 : e477.diff ⟨4, by decide⟩ = e3464 := by with_unfolding_all rfl

theorem hessian_identity_5_5 : e477.diff ⟨5, by decide⟩ = e3552 := by with_unfolding_all rfl

theorem hessian_identity_5_6 : e477.diff ⟨6, by decide⟩ = e3617 := by with_unfolding_all rfl

theorem hessian_identity_5_7 : e477.diff ⟨7, by decide⟩ = e3677 := by with_unfolding_all rfl

theorem hessian_identity_5_8 : e477.diff ⟨8, by decide⟩ = e475 := by with_unfolding_all rfl

theorem hessian_identity_5_9 : e477.diff ⟨9, by decide⟩ = e3678 := by with_unfolding_all rfl

theorem hessian_identity_5_10 : e477.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_11 : e477.diff ⟨11, by decide⟩ = e3743 := by with_unfolding_all rfl

theorem hessian_identity_5_12 : e477.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_5_13 : e477.diff ⟨13, by decide⟩ = e3744 := by with_unfolding_all rfl

theorem gradient_identity_6 : e133.diff ⟨6, by decide⟩ = e567 := by with_unfolding_all rfl

theorem hessian_identity_6_0 : e567.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_1 : e567.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_2 : e567.diff ⟨2, by decide⟩ = e3912 := by with_unfolding_all rfl

theorem hessian_identity_6_3 : e567.diff ⟨3, by decide⟩ = e3977 := by with_unfolding_all rfl

theorem hessian_identity_6_4 : e567.diff ⟨4, by decide⟩ = e4139 := by with_unfolding_all rfl

theorem hessian_identity_6_5 : e567.diff ⟨5, by decide⟩ = e4204 := by with_unfolding_all rfl

theorem hessian_identity_6_6 : e567.diff ⟨6, by decide⟩ = e4380 := by with_unfolding_all rfl

theorem hessian_identity_6_7 : e567.diff ⟨7, by decide⟩ = e4447 := by with_unfolding_all rfl

theorem hessian_identity_6_8 : e567.diff ⟨8, by decide⟩ = e565 := by with_unfolding_all rfl

theorem hessian_identity_6_9 : e567.diff ⟨9, by decide⟩ = e4450 := by with_unfolding_all rfl

theorem hessian_identity_6_10 : e567.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_11 : e567.diff ⟨11, by decide⟩ = e4625 := by with_unfolding_all rfl

theorem hessian_identity_6_12 : e567.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_6_13 : e567.diff ⟨13, by decide⟩ = e4628 := by with_unfolding_all rfl

theorem gradient_identity_7 : e133.diff ⟨7, by decide⟩ = e603 := by with_unfolding_all rfl

theorem hessian_identity_7_0 : e603.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_1 : e603.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_2 : e603.diff ⟨2, by decide⟩ = e4695 := by with_unfolding_all rfl

theorem hessian_identity_7_3 : e603.diff ⟨3, by decide⟩ = e4755 := by with_unfolding_all rfl

theorem hessian_identity_7_4 : e603.diff ⟨4, by decide⟩ = e4822 := by with_unfolding_all rfl

theorem hessian_identity_7_5 : e603.diff ⟨5, by decide⟩ = e4882 := by with_unfolding_all rfl

theorem hessian_identity_7_6 : e603.diff ⟨6, by decide⟩ = e4949 := by with_unfolding_all rfl

theorem hessian_identity_7_7 : e603.diff ⟨7, by decide⟩ = e5016 := by with_unfolding_all rfl

theorem hessian_identity_7_8 : e603.diff ⟨8, by decide⟩ = e601 := by with_unfolding_all rfl

theorem hessian_identity_7_9 : e603.diff ⟨9, by decide⟩ = e5017 := by with_unfolding_all rfl

theorem hessian_identity_7_10 : e603.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_11 : e603.diff ⟨11, by decide⟩ = e5084 := by with_unfolding_all rfl

theorem hessian_identity_7_12 : e603.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_7_13 : e603.diff ⟨13, by decide⟩ = e5085 := by with_unfolding_all rfl

theorem gradient_identity_8 : e133.diff ⟨8, by decide⟩ = e121 := by with_unfolding_all rfl

theorem hessian_identity_8_0 : e121.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_1 : e121.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_2 : e121.diff ⟨2, by decide⟩ = e280 := by with_unfolding_all rfl

theorem hessian_identity_8_3 : e121.diff ⟨3, by decide⟩ = e327 := by with_unfolding_all rfl

theorem hessian_identity_8_4 : e121.diff ⟨4, by decide⟩ = e428 := by with_unfolding_all rfl

theorem hessian_identity_8_5 : e121.diff ⟨5, by decide⟩ = e475 := by with_unfolding_all rfl

theorem hessian_identity_8_6 : e121.diff ⟨6, by decide⟩ = e565 := by with_unfolding_all rfl

theorem hessian_identity_8_7 : e121.diff ⟨7, by decide⟩ = e601 := by with_unfolding_all rfl

theorem hessian_identity_8_8 : e121.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_9 : e121.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_10 : e121.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_11 : e121.diff ⟨11, by decide⟩ = e717 := by with_unfolding_all rfl

theorem hessian_identity_8_12 : e121.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_8_13 : e121.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_9 : e133.diff ⟨9, by decide⟩ = e604 := by with_unfolding_all rfl

theorem hessian_identity_9_0 : e604.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_1 : e604.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_2 : e604.diff ⟨2, by decide⟩ = e5087 := by with_unfolding_all rfl

theorem hessian_identity_9_3 : e604.diff ⟨3, by decide⟩ = e5088 := by with_unfolding_all rfl

theorem hessian_identity_9_4 : e604.diff ⟨4, by decide⟩ = e5090 := by with_unfolding_all rfl

theorem hessian_identity_9_5 : e604.diff ⟨5, by decide⟩ = e5091 := by with_unfolding_all rfl

theorem hessian_identity_9_6 : e604.diff ⟨6, by decide⟩ = e5093 := by with_unfolding_all rfl

theorem hessian_identity_9_7 : e604.diff ⟨7, by decide⟩ = e5094 := by with_unfolding_all rfl

theorem hessian_identity_9_8 : e604.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_9 : e604.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_10 : e604.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_11 : e604.diff ⟨11, by decide⟩ = e5097 := by with_unfolding_all rfl

theorem hessian_identity_9_12 : e604.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_9_13 : e604.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_10 : e133.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_10_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_11 : e133.diff ⟨11, by decide⟩ = e719 := by with_unfolding_all rfl

theorem hessian_identity_11_0 : e719.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_1 : e719.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_2 : e719.diff ⟨2, by decide⟩ = e5273 := by with_unfolding_all rfl

theorem hessian_identity_11_3 : e719.diff ⟨3, by decide⟩ = e5338 := by with_unfolding_all rfl

theorem hessian_identity_11_4 : e719.diff ⟨4, by decide⟩ = e5505 := by with_unfolding_all rfl

theorem hessian_identity_11_5 : e719.diff ⟨5, by decide⟩ = e5570 := by with_unfolding_all rfl

theorem hessian_identity_11_6 : e719.diff ⟨6, by decide⟩ = e5739 := by with_unfolding_all rfl

theorem hessian_identity_11_7 : e719.diff ⟨7, by decide⟩ = e5806 := by with_unfolding_all rfl

theorem hessian_identity_11_8 : e719.diff ⟨8, by decide⟩ = e717 := by with_unfolding_all rfl

theorem hessian_identity_11_9 : e719.diff ⟨9, by decide⟩ = e5808 := by with_unfolding_all rfl

theorem hessian_identity_11_10 : e719.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_11 : e719.diff ⟨11, by decide⟩ = e6036 := by with_unfolding_all rfl

theorem hessian_identity_11_12 : e719.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_11_13 : e719.diff ⟨13, by decide⟩ = e6039 := by with_unfolding_all rfl

theorem gradient_identity_12 : e133.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_0 : e16.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_1 : e16.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_2 : e16.diff ⟨2, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_3 : e16.diff ⟨3, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_4 : e16.diff ⟨4, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_5 : e16.diff ⟨5, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_6 : e16.diff ⟨6, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_7 : e16.diff ⟨7, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_8 : e16.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_9 : e16.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_10 : e16.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_11 : e16.diff ⟨11, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_12 : e16.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_12_13 : e16.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

theorem gradient_identity_13 : e133.diff ⟨13, by decide⟩ = e720 := by with_unfolding_all rfl

theorem hessian_identity_13_0 : e720.diff ⟨0, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_1 : e720.diff ⟨1, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_2 : e720.diff ⟨2, by decide⟩ = e6041 := by with_unfolding_all rfl

theorem hessian_identity_13_3 : e720.diff ⟨3, by decide⟩ = e6042 := by with_unfolding_all rfl

theorem hessian_identity_13_4 : e720.diff ⟨4, by decide⟩ = e6044 := by with_unfolding_all rfl

theorem hessian_identity_13_5 : e720.diff ⟨5, by decide⟩ = e6045 := by with_unfolding_all rfl

theorem hessian_identity_13_6 : e720.diff ⟨6, by decide⟩ = e6047 := by with_unfolding_all rfl

theorem hessian_identity_13_7 : e720.diff ⟨7, by decide⟩ = e6048 := by with_unfolding_all rfl

theorem hessian_identity_13_8 : e720.diff ⟨8, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_9 : e720.diff ⟨9, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_10 : e720.diff ⟨10, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_11 : e720.diff ⟨11, by decide⟩ = e6050 := by with_unfolding_all rfl

theorem hessian_identity_13_12 : e720.diff ⟨12, by decide⟩ = e16 := by with_unfolding_all rfl

theorem hessian_identity_13_13 : e720.diff ⟨13, by decide⟩ = e16 := by with_unfolding_all rfl

def gradientBalls : Fin 14 → Ball := ![b16, b16, b282, b329, b430, b477, b567, b603, b121, b604, b16, b719, b16, b720]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h16
  · rw [gradient_identity_1]; exact h16
  · rw [gradient_identity_2]; exact h282
  · rw [gradient_identity_3]; exact h329
  · rw [gradient_identity_4]; exact h430
  · rw [gradient_identity_5]; exact h477
  · rw [gradient_identity_6]; exact h567
  · rw [gradient_identity_7]; exact h603
  · rw [gradient_identity_8]; exact h121
  · rw [gradient_identity_9]; exact h604
  · rw [gradient_identity_10]; exact h16
  · rw [gradient_identity_11]; exact h719
  · rw [gradient_identity_12]; exact h16
  · rw [gradient_identity_13]; exact h720

def hessianBalls : Fin 14 → Fin 14 → Ball := ![![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b978, b1053, b1275, b1350, b1544, b1627, b280, b1630, b16, b1829, b16, b1832],
  ![b16, b16, b1901, b1991, b2056, b2144, b2209, b2269, b327, b2270, b16, b2335, b16, b2336],
  ![b16, b16, b2525, b2590, b2780, b2845, b3007, b3074, b428, b3077, b16, b3244, b16, b3247],
  ![b16, b16, b3313, b3399, b3464, b3552, b3617, b3677, b475, b3678, b16, b3743, b16, b3744],
  ![b16, b16, b3912, b3977, b4139, b4204, b4380, b4447, b565, b4450, b16, b4625, b16, b4628],
  ![b16, b16, b4695, b4755, b4822, b4882, b4949, b5016, b601, b5017, b16, b5084, b16, b5085],
  ![b16, b16, b280, b327, b428, b475, b565, b601, b16, b16, b16, b717, b16, b16],
  ![b16, b16, b5087, b5088, b5090, b5091, b5093, b5094, b16, b16, b16, b5097, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b5273, b5338, b5505, b5570, b5739, b5806, b717, b5808, b16, b6036, b16, b6039],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b6041, b6042, b6044, b6045, b6047, b6048, b16, b16, b16, b6050, b16, b16]]

theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩).diff j).diff k) (hessianBalls j k) := by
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
  · rw [gradient_identity_2, hessian_identity_2_2]; exact h978
  · rw [gradient_identity_2, hessian_identity_2_3]; exact h1053
  · rw [gradient_identity_2, hessian_identity_2_4]; exact h1275
  · rw [gradient_identity_2, hessian_identity_2_5]; exact h1350
  · rw [gradient_identity_2, hessian_identity_2_6]; exact h1544
  · rw [gradient_identity_2, hessian_identity_2_7]; exact h1627
  · rw [gradient_identity_2, hessian_identity_2_8]; exact h280
  · rw [gradient_identity_2, hessian_identity_2_9]; exact h1630
  · rw [gradient_identity_2, hessian_identity_2_10]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_11]; exact h1829
  · rw [gradient_identity_2, hessian_identity_2_12]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_13]; exact h1832
  · rw [gradient_identity_3, hessian_identity_3_0]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_1]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_2]; exact h1901
  · rw [gradient_identity_3, hessian_identity_3_3]; exact h1991
  · rw [gradient_identity_3, hessian_identity_3_4]; exact h2056
  · rw [gradient_identity_3, hessian_identity_3_5]; exact h2144
  · rw [gradient_identity_3, hessian_identity_3_6]; exact h2209
  · rw [gradient_identity_3, hessian_identity_3_7]; exact h2269
  · rw [gradient_identity_3, hessian_identity_3_8]; exact h327
  · rw [gradient_identity_3, hessian_identity_3_9]; exact h2270
  · rw [gradient_identity_3, hessian_identity_3_10]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_11]; exact h2335
  · rw [gradient_identity_3, hessian_identity_3_12]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_13]; exact h2336
  · rw [gradient_identity_4, hessian_identity_4_0]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_1]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_2]; exact h2525
  · rw [gradient_identity_4, hessian_identity_4_3]; exact h2590
  · rw [gradient_identity_4, hessian_identity_4_4]; exact h2780
  · rw [gradient_identity_4, hessian_identity_4_5]; exact h2845
  · rw [gradient_identity_4, hessian_identity_4_6]; exact h3007
  · rw [gradient_identity_4, hessian_identity_4_7]; exact h3074
  · rw [gradient_identity_4, hessian_identity_4_8]; exact h428
  · rw [gradient_identity_4, hessian_identity_4_9]; exact h3077
  · rw [gradient_identity_4, hessian_identity_4_10]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_11]; exact h3244
  · rw [gradient_identity_4, hessian_identity_4_12]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_13]; exact h3247
  · rw [gradient_identity_5, hessian_identity_5_0]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_1]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_2]; exact h3313
  · rw [gradient_identity_5, hessian_identity_5_3]; exact h3399
  · rw [gradient_identity_5, hessian_identity_5_4]; exact h3464
  · rw [gradient_identity_5, hessian_identity_5_5]; exact h3552
  · rw [gradient_identity_5, hessian_identity_5_6]; exact h3617
  · rw [gradient_identity_5, hessian_identity_5_7]; exact h3677
  · rw [gradient_identity_5, hessian_identity_5_8]; exact h475
  · rw [gradient_identity_5, hessian_identity_5_9]; exact h3678
  · rw [gradient_identity_5, hessian_identity_5_10]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_11]; exact h3743
  · rw [gradient_identity_5, hessian_identity_5_12]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_13]; exact h3744
  · rw [gradient_identity_6, hessian_identity_6_0]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_1]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_2]; exact h3912
  · rw [gradient_identity_6, hessian_identity_6_3]; exact h3977
  · rw [gradient_identity_6, hessian_identity_6_4]; exact h4139
  · rw [gradient_identity_6, hessian_identity_6_5]; exact h4204
  · rw [gradient_identity_6, hessian_identity_6_6]; exact h4380
  · rw [gradient_identity_6, hessian_identity_6_7]; exact h4447
  · rw [gradient_identity_6, hessian_identity_6_8]; exact h565
  · rw [gradient_identity_6, hessian_identity_6_9]; exact h4450
  · rw [gradient_identity_6, hessian_identity_6_10]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_11]; exact h4625
  · rw [gradient_identity_6, hessian_identity_6_12]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_13]; exact h4628
  · rw [gradient_identity_7, hessian_identity_7_0]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_1]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_2]; exact h4695
  · rw [gradient_identity_7, hessian_identity_7_3]; exact h4755
  · rw [gradient_identity_7, hessian_identity_7_4]; exact h4822
  · rw [gradient_identity_7, hessian_identity_7_5]; exact h4882
  · rw [gradient_identity_7, hessian_identity_7_6]; exact h4949
  · rw [gradient_identity_7, hessian_identity_7_7]; exact h5016
  · rw [gradient_identity_7, hessian_identity_7_8]; exact h601
  · rw [gradient_identity_7, hessian_identity_7_9]; exact h5017
  · rw [gradient_identity_7, hessian_identity_7_10]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_11]; exact h5084
  · rw [gradient_identity_7, hessian_identity_7_12]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_13]; exact h5085
  · rw [gradient_identity_8, hessian_identity_8_0]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_1]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_2]; exact h280
  · rw [gradient_identity_8, hessian_identity_8_3]; exact h327
  · rw [gradient_identity_8, hessian_identity_8_4]; exact h428
  · rw [gradient_identity_8, hessian_identity_8_5]; exact h475
  · rw [gradient_identity_8, hessian_identity_8_6]; exact h565
  · rw [gradient_identity_8, hessian_identity_8_7]; exact h601
  · rw [gradient_identity_8, hessian_identity_8_8]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_9]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_10]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_11]; exact h717
  · rw [gradient_identity_8, hessian_identity_8_12]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_13]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_0]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_1]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_2]; exact h5087
  · rw [gradient_identity_9, hessian_identity_9_3]; exact h5088
  · rw [gradient_identity_9, hessian_identity_9_4]; exact h5090
  · rw [gradient_identity_9, hessian_identity_9_5]; exact h5091
  · rw [gradient_identity_9, hessian_identity_9_6]; exact h5093
  · rw [gradient_identity_9, hessian_identity_9_7]; exact h5094
  · rw [gradient_identity_9, hessian_identity_9_8]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_9]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_10]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_11]; exact h5097
  · rw [gradient_identity_9, hessian_identity_9_12]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_13]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_0]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_1]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_2]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_3]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_4]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_5]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_6]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_7]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_8]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_9]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_10]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_11]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_12]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_13]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_0]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_1]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_2]; exact h5273
  · rw [gradient_identity_11, hessian_identity_11_3]; exact h5338
  · rw [gradient_identity_11, hessian_identity_11_4]; exact h5505
  · rw [gradient_identity_11, hessian_identity_11_5]; exact h5570
  · rw [gradient_identity_11, hessian_identity_11_6]; exact h5739
  · rw [gradient_identity_11, hessian_identity_11_7]; exact h5806
  · rw [gradient_identity_11, hessian_identity_11_8]; exact h717
  · rw [gradient_identity_11, hessian_identity_11_9]; exact h5808
  · rw [gradient_identity_11, hessian_identity_11_10]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_11]; exact h6036
  · rw [gradient_identity_11, hessian_identity_11_12]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_13]; exact h6039
  · rw [gradient_identity_12, hessian_identity_12_0]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_1]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_2]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_3]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_4]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_5]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_6]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_7]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_8]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_9]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_10]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_11]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_12]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_13]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_0]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_1]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_2]; exact h6041
  · rw [gradient_identity_13, hessian_identity_13_3]; exact h6042
  · rw [gradient_identity_13, hessian_identity_13_4]; exact h6044
  · rw [gradient_identity_13, hessian_identity_13_5]; exact h6045
  · rw [gradient_identity_13, hessian_identity_13_6]; exact h6047
  · rw [gradient_identity_13, hessian_identity_13_7]; exact h6048
  · rw [gradient_identity_13, hessian_identity_13_8]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_9]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_10]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_11]; exact h6050
  · rw [gradient_identity_13, hessian_identity_13_12]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_13]; exact h16

#print axioms optical_enclosure

end Risley.P2SevenS000A1Box
