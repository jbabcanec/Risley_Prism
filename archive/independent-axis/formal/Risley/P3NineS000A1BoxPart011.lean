import Risley.P3NineS000A1BoxPart010

namespace Risley.P3NineS000A1Box

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

theorem derivative_1104_5 : e1104.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_5) (congrArg (Expr.smartMul e1103) derivative_183_5)).trans (by with_unfolding_all rfl)

theorem derivative_1105_5 : e1105.diff ⟨5, by decide⟩ = e12920 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_5) (congrArg (Expr.smartMul e1104) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1106_5 : e1106.diff ⟨5, by decide⟩ = e12921 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_5) (congrArg (Expr.smartMul e1102) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1107_5 : e1107.diff ⟨5, by decide⟩ = e12924 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_5) (congrArg (Expr.smartMul e1106) derivative_168_5)).trans (by with_unfolding_all rfl)

theorem derivative_1108_5 : e1108.diff ⟨5, by decide⟩ = e12925 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_5) (congrArg (Expr.smartMul e1102) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1109_5 : e1109.diff ⟨5, by decide⟩ = e12928 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_5) (congrArg (Expr.smartMul e1108) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_1110_5 : e1110.diff ⟨5, by decide⟩ = e12929 := (congrArg₂ Expr.smartAdd derivative_1109_5 derivative_1109_5).trans (by with_unfolding_all rfl)

theorem derivative_1111_5 : e1111.diff ⟨5, by decide⟩ = e12930 := (congrArg Expr.smartNeg derivative_1110_5).trans (by with_unfolding_all rfl)

theorem derivative_1112_5 : e1112.diff ⟨5, by decide⟩ = e12933 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_5) (congrArg (Expr.smartMul e1111) derivative_257_5)).trans (by with_unfolding_all rfl)

theorem derivative_1113_5 : e1113.diff ⟨5, by decide⟩ = e12936 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_5) (congrArg (Expr.smartMul e1112) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1114_5 : e1114.diff ⟨5, by decide⟩ = e12939 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_5) (congrArg (Expr.smartMul e1108) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1115_5 : e1115.diff ⟨5, by decide⟩ = e12940 := (congrArg₂ Expr.smartAdd derivative_1113_5 derivative_1114_5).trans (by with_unfolding_all rfl)

theorem derivative_1116_5 : e1116.diff ⟨5, by decide⟩ = e12943 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_5) (congrArg (Expr.smartMul e1115) derivative_172_5)).trans (by with_unfolding_all rfl)

theorem derivative_1117_5 : e1117.diff ⟨5, by decide⟩ = e12944 := (congrArg₂ Expr.smartAdd derivative_1107_5 derivative_1116_5).trans (by with_unfolding_all rfl)

theorem derivative_1118_5 : e1118.diff ⟨5, by decide⟩ = e12947 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_5) (congrArg (Expr.smartMul e1117) derivative_251_5)).trans (by with_unfolding_all rfl)

theorem derivative_1119_5 : e1119.diff ⟨5, by decide⟩ = e12950 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_5) (congrArg (Expr.smartMul e1118) derivative_179_5)).trans (by with_unfolding_all rfl)

theorem derivative_1120_5 : e1120.diff ⟨5, by decide⟩ = e12951 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_5) (congrArg (Expr.smartMul e1112) derivative_154_5)).trans (by with_unfolding_all rfl)

theorem derivative_1121_5 : e1121.diff ⟨5, by decide⟩ = e12952 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_5) (congrArg (Expr.smartMul e1102) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_1122_5 : e1122.diff ⟨5, by decide⟩ = e12953 := (congrArg₂ Expr.smartAdd derivative_1120_5 derivative_1121_5).trans (by with_unfolding_all rfl)

theorem derivative_1123_5 : e1123.diff ⟨5, by decide⟩ = e12956 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_5) (congrArg (Expr.smartMul e1122) derivative_181_5)).trans (by with_unfolding_all rfl)

theorem derivative_1124_5 : e1124.diff ⟨5, by decide⟩ = e12957 := (congrArg₂ Expr.smartAdd derivative_1119_5 derivative_1123_5).trans (by with_unfolding_all rfl)

theorem derivative_1125_5 : e1125.diff ⟨5, by decide⟩ = e12958 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_5) (congrArg (Expr.smartMul e1124) derivative_186_5)).trans (by with_unfolding_all rfl)

theorem derivative_1126_5 : e1126.diff ⟨5, by decide⟩ = e12959 := (congrArg₂ Expr.smartAdd derivative_1105_5 derivative_1125_5).trans (by with_unfolding_all rfl)

theorem derivative_1127_5 : e1127.diff ⟨5, by decide⟩ = e12962 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_5) (congrArg (Expr.smartMul e1115) derivative_260_5)).trans (by with_unfolding_all rfl)

theorem derivative_1128_5 : e1128.diff ⟨5, by decide⟩ = e12965 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_5) (congrArg (Expr.smartMul e1127) derivative_176_5)).trans (by with_unfolding_all rfl)

theorem derivative_1129_5 : e1129.diff ⟨5, by decide⟩ = e12968 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_5) (congrArg (Expr.smartMul e1108) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1130_5 : e1130.diff ⟨5, by decide⟩ = e12971 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_5) (congrArg (Expr.smartMul e1112) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1131_5 : e1131.diff ⟨5, by decide⟩ = e12972 := (congrArg Expr.smartNeg derivative_1130_5).trans (by with_unfolding_all rfl)

theorem derivative_1132_5 : e1132.diff ⟨5, by decide⟩ = e12973 := (congrArg₂ Expr.smartAdd derivative_1129_5 derivative_1131_5).trans (by with_unfolding_all rfl)

theorem derivative_1133_5 : e1133.diff ⟨5, by decide⟩ = e12976 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_5) (congrArg (Expr.smartMul e1132) derivative_177_5)).trans (by with_unfolding_all rfl)

theorem derivative_1134_5 : e1134.diff ⟨5, by decide⟩ = e12977 := (congrArg₂ Expr.smartAdd derivative_1128_5 derivative_1133_5).trans (by with_unfolding_all rfl)

theorem derivative_1135_5 : e1135.diff ⟨5, by decide⟩ = e12978 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_5) (congrArg (Expr.smartMul e1134) derivative_188_5)).trans (by with_unfolding_all rfl)

theorem derivative_1136_5 : e1136.diff ⟨5, by decide⟩ = e12979 := (congrArg₂ Expr.smartAdd derivative_1126_5 derivative_1135_5).trans (by with_unfolding_all rfl)

theorem derivative_1101_6 : e1101.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_6 derivative_149_6).trans (by with_unfolding_all rfl)

theorem derivative_1102_6 : e1102.diff ⟨6, by decide⟩ = e12980 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_6) (congrArg (Expr.smartMul e1101) derivative_243_6)).trans (by with_unfolding_all rfl)

theorem derivative_1103_6 : e1103.diff ⟨6, by decide⟩ = e12983 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_6) (congrArg (Expr.smartMul e1102) derivative_241_6)).trans (by with_unfolding_all rfl)

theorem derivative_1104_6 : e1104.diff ⟨6, by decide⟩ = e12986 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_6) (congrArg (Expr.smartMul e1103) derivative_183_6)).trans (by with_unfolding_all rfl)

theorem derivative_1105_6 : e1105.diff ⟨6, by decide⟩ = e12989 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_6) (congrArg (Expr.smartMul e1104) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1106_6 : e1106.diff ⟨6, by decide⟩ = e12990 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_6) (congrArg (Expr.smartMul e1102) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1107_6 : e1107.diff ⟨6, by decide⟩ = e12993 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_6) (congrArg (Expr.smartMul e1106) derivative_168_6)).trans (by with_unfolding_all rfl)

theorem derivative_1108_6 : e1108.diff ⟨6, by decide⟩ = e12994 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_6) (congrArg (Expr.smartMul e1102) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1109_6 : e1109.diff ⟨6, by decide⟩ = e12997 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_6) (congrArg (Expr.smartMul e1108) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_1110_6 : e1110.diff ⟨6, by decide⟩ = e12998 := (congrArg₂ Expr.smartAdd derivative_1109_6 derivative_1109_6).trans (by with_unfolding_all rfl)

theorem derivative_1111_6 : e1111.diff ⟨6, by decide⟩ = e12999 := (congrArg Expr.smartNeg derivative_1110_6).trans (by with_unfolding_all rfl)

theorem derivative_1112_6 : e1112.diff ⟨6, by decide⟩ = e13002 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_6) (congrArg (Expr.smartMul e1111) derivative_257_6)).trans (by with_unfolding_all rfl)

theorem derivative_1113_6 : e1113.diff ⟨6, by decide⟩ = e13003 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_6) (congrArg (Expr.smartMul e1112) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1114_6 : e1114.diff ⟨6, by decide⟩ = e13004 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_6) (congrArg (Expr.smartMul e1108) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1115_6 : e1115.diff ⟨6, by decide⟩ = e13005 := (congrArg₂ Expr.smartAdd derivative_1113_6 derivative_1114_6).trans (by with_unfolding_all rfl)

theorem derivative_1116_6 : e1116.diff ⟨6, by decide⟩ = e13008 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_6) (congrArg (Expr.smartMul e1115) derivative_172_6)).trans (by with_unfolding_all rfl)

theorem derivative_1117_6 : e1117.diff ⟨6, by decide⟩ = e13009 := (congrArg₂ Expr.smartAdd derivative_1107_6 derivative_1116_6).trans (by with_unfolding_all rfl)

theorem derivative_1118_6 : e1118.diff ⟨6, by decide⟩ = e13012 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_6) (congrArg (Expr.smartMul e1117) derivative_251_6)).trans (by with_unfolding_all rfl)

theorem derivative_1119_6 : e1119.diff ⟨6, by decide⟩ = e13015 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_6) (congrArg (Expr.smartMul e1118) derivative_179_6)).trans (by with_unfolding_all rfl)

theorem derivative_1120_6 : e1120.diff ⟨6, by decide⟩ = e13018 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_6) (congrArg (Expr.smartMul e1112) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_1121_6 : e1121.diff ⟨6, by decide⟩ = e13021 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_6) (congrArg (Expr.smartMul e1102) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_1122_6 : e1122.diff ⟨6, by decide⟩ = e13022 := (congrArg₂ Expr.smartAdd derivative_1120_6 derivative_1121_6).trans (by with_unfolding_all rfl)

theorem derivative_1123_6 : e1123.diff ⟨6, by decide⟩ = e13025 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_6) (congrArg (Expr.smartMul e1122) derivative_181_6)).trans (by with_unfolding_all rfl)

theorem derivative_1124_6 : e1124.diff ⟨6, by decide⟩ = e13026 := (congrArg₂ Expr.smartAdd derivative_1119_6 derivative_1123_6).trans (by with_unfolding_all rfl)

theorem derivative_1125_6 : e1125.diff ⟨6, by decide⟩ = e13029 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_6) (congrArg (Expr.smartMul e1124) derivative_186_6)).trans (by with_unfolding_all rfl)

theorem derivative_1126_6 : e1126.diff ⟨6, by decide⟩ = e13030 := (congrArg₂ Expr.smartAdd derivative_1105_6 derivative_1125_6).trans (by with_unfolding_all rfl)

theorem derivative_1127_6 : e1127.diff ⟨6, by decide⟩ = e13033 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_6) (congrArg (Expr.smartMul e1115) derivative_260_6)).trans (by with_unfolding_all rfl)

theorem derivative_1128_6 : e1128.diff ⟨6, by decide⟩ = e13036 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_6) (congrArg (Expr.smartMul e1127) derivative_176_6)).trans (by with_unfolding_all rfl)

theorem derivative_1129_6 : e1129.diff ⟨6, by decide⟩ = e13037 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_6) (congrArg (Expr.smartMul e1108) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1130_6 : e1130.diff ⟨6, by decide⟩ = e13038 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_6) (congrArg (Expr.smartMul e1112) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1131_6 : e1131.diff ⟨6, by decide⟩ = e13039 := (congrArg Expr.smartNeg derivative_1130_6).trans (by with_unfolding_all rfl)

theorem derivative_1132_6 : e1132.diff ⟨6, by decide⟩ = e13040 := (congrArg₂ Expr.smartAdd derivative_1129_6 derivative_1131_6).trans (by with_unfolding_all rfl)

theorem derivative_1133_6 : e1133.diff ⟨6, by decide⟩ = e13043 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_6) (congrArg (Expr.smartMul e1132) derivative_177_6)).trans (by with_unfolding_all rfl)

theorem derivative_1134_6 : e1134.diff ⟨6, by decide⟩ = e13044 := (congrArg₂ Expr.smartAdd derivative_1128_6 derivative_1133_6).trans (by with_unfolding_all rfl)

theorem derivative_1135_6 : e1135.diff ⟨6, by decide⟩ = e13045 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_6) (congrArg (Expr.smartMul e1134) derivative_188_6)).trans (by with_unfolding_all rfl)

theorem derivative_1136_6 : e1136.diff ⟨6, by decide⟩ = e13046 := (congrArg₂ Expr.smartAdd derivative_1126_6 derivative_1135_6).trans (by with_unfolding_all rfl)

theorem derivative_1101_7 : e1101.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_7 derivative_149_7).trans (by with_unfolding_all rfl)

theorem derivative_1102_7 : e1102.diff ⟨7, by decide⟩ = e13047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_7) (congrArg (Expr.smartMul e1101) derivative_243_7)).trans (by with_unfolding_all rfl)

theorem derivative_1103_7 : e1103.diff ⟨7, by decide⟩ = e13050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_7) (congrArg (Expr.smartMul e1102) derivative_241_7)).trans (by with_unfolding_all rfl)

theorem derivative_1104_7 : e1104.diff ⟨7, by decide⟩ = e13053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_7) (congrArg (Expr.smartMul e1103) derivative_183_7)).trans (by with_unfolding_all rfl)

theorem derivative_1105_7 : e1105.diff ⟨7, by decide⟩ = e13056 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_7) (congrArg (Expr.smartMul e1104) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1106_7 : e1106.diff ⟨7, by decide⟩ = e13057 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_7) (congrArg (Expr.smartMul e1102) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1107_7 : e1107.diff ⟨7, by decide⟩ = e13060 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_7) (congrArg (Expr.smartMul e1106) derivative_168_7)).trans (by with_unfolding_all rfl)

theorem derivative_1108_7 : e1108.diff ⟨7, by decide⟩ = e13061 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_7) (congrArg (Expr.smartMul e1102) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1109_7 : e1109.diff ⟨7, by decide⟩ = e13064 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_7) (congrArg (Expr.smartMul e1108) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_1110_7 : e1110.diff ⟨7, by decide⟩ = e13065 := (congrArg₂ Expr.smartAdd derivative_1109_7 derivative_1109_7).trans (by with_unfolding_all rfl)

theorem derivative_1111_7 : e1111.diff ⟨7, by decide⟩ = e13066 := (congrArg Expr.smartNeg derivative_1110_7).trans (by with_unfolding_all rfl)

theorem derivative_1112_7 : e1112.diff ⟨7, by decide⟩ = e13069 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_7) (congrArg (Expr.smartMul e1111) derivative_257_7)).trans (by with_unfolding_all rfl)

theorem derivative_1113_7 : e1113.diff ⟨7, by decide⟩ = e13070 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_7) (congrArg (Expr.smartMul e1112) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1114_7 : e1114.diff ⟨7, by decide⟩ = e13071 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_7) (congrArg (Expr.smartMul e1108) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1115_7 : e1115.diff ⟨7, by decide⟩ = e13072 := (congrArg₂ Expr.smartAdd derivative_1113_7 derivative_1114_7).trans (by with_unfolding_all rfl)

theorem derivative_1116_7 : e1116.diff ⟨7, by decide⟩ = e13075 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_7) (congrArg (Expr.smartMul e1115) derivative_172_7)).trans (by with_unfolding_all rfl)

theorem derivative_1117_7 : e1117.diff ⟨7, by decide⟩ = e13076 := (congrArg₂ Expr.smartAdd derivative_1107_7 derivative_1116_7).trans (by with_unfolding_all rfl)

theorem derivative_1118_7 : e1118.diff ⟨7, by decide⟩ = e13079 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_7) (congrArg (Expr.smartMul e1117) derivative_251_7)).trans (by with_unfolding_all rfl)

theorem derivative_1119_7 : e1119.diff ⟨7, by decide⟩ = e13082 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_7) (congrArg (Expr.smartMul e1118) derivative_179_7)).trans (by with_unfolding_all rfl)

theorem derivative_1120_7 : e1120.diff ⟨7, by decide⟩ = e13085 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_7) (congrArg (Expr.smartMul e1112) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_1121_7 : e1121.diff ⟨7, by decide⟩ = e13088 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_7) (congrArg (Expr.smartMul e1102) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_1122_7 : e1122.diff ⟨7, by decide⟩ = e13089 := (congrArg₂ Expr.smartAdd derivative_1120_7 derivative_1121_7).trans (by with_unfolding_all rfl)

theorem derivative_1123_7 : e1123.diff ⟨7, by decide⟩ = e13092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_7) (congrArg (Expr.smartMul e1122) derivative_181_7)).trans (by with_unfolding_all rfl)

theorem derivative_1124_7 : e1124.diff ⟨7, by decide⟩ = e13093 := (congrArg₂ Expr.smartAdd derivative_1119_7 derivative_1123_7).trans (by with_unfolding_all rfl)

theorem derivative_1125_7 : e1125.diff ⟨7, by decide⟩ = e13096 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_7) (congrArg (Expr.smartMul e1124) derivative_186_7)).trans (by with_unfolding_all rfl)

theorem derivative_1126_7 : e1126.diff ⟨7, by decide⟩ = e13097 := (congrArg₂ Expr.smartAdd derivative_1105_7 derivative_1125_7).trans (by with_unfolding_all rfl)

theorem derivative_1127_7 : e1127.diff ⟨7, by decide⟩ = e13100 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_7) (congrArg (Expr.smartMul e1115) derivative_260_7)).trans (by with_unfolding_all rfl)

theorem derivative_1128_7 : e1128.diff ⟨7, by decide⟩ = e13103 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_7) (congrArg (Expr.smartMul e1127) derivative_176_7)).trans (by with_unfolding_all rfl)

theorem derivative_1129_7 : e1129.diff ⟨7, by decide⟩ = e13104 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_7) (congrArg (Expr.smartMul e1108) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1130_7 : e1130.diff ⟨7, by decide⟩ = e13105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_7) (congrArg (Expr.smartMul e1112) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1131_7 : e1131.diff ⟨7, by decide⟩ = e13106 := (congrArg Expr.smartNeg derivative_1130_7).trans (by with_unfolding_all rfl)

theorem derivative_1132_7 : e1132.diff ⟨7, by decide⟩ = e13107 := (congrArg₂ Expr.smartAdd derivative_1129_7 derivative_1131_7).trans (by with_unfolding_all rfl)

theorem derivative_1133_7 : e1133.diff ⟨7, by decide⟩ = e13110 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_7) (congrArg (Expr.smartMul e1132) derivative_177_7)).trans (by with_unfolding_all rfl)

theorem derivative_1134_7 : e1134.diff ⟨7, by decide⟩ = e13111 := (congrArg₂ Expr.smartAdd derivative_1128_7 derivative_1133_7).trans (by with_unfolding_all rfl)

theorem derivative_1135_7 : e1135.diff ⟨7, by decide⟩ = e13112 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_7) (congrArg (Expr.smartMul e1134) derivative_188_7)).trans (by with_unfolding_all rfl)

theorem derivative_1136_7 : e1136.diff ⟨7, by decide⟩ = e13113 := (congrArg₂ Expr.smartAdd derivative_1126_7 derivative_1135_7).trans (by with_unfolding_all rfl)

theorem derivative_1101_8 : e1101.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_8 derivative_149_8).trans (by with_unfolding_all rfl)

theorem derivative_1102_8 : e1102.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_8) (congrArg (Expr.smartMul e1101) derivative_243_8)).trans (by with_unfolding_all rfl)

theorem derivative_1103_8 : e1103.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_8) (congrArg (Expr.smartMul e1102) derivative_241_8)).trans (by with_unfolding_all rfl)

theorem derivative_1104_8 : e1104.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_8) (congrArg (Expr.smartMul e1103) derivative_183_8)).trans (by with_unfolding_all rfl)

theorem derivative_1105_8 : e1105.diff ⟨8, by decide⟩ = e13114 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_8) (congrArg (Expr.smartMul e1104) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1106_8 : e1106.diff ⟨8, by decide⟩ = e13115 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_8) (congrArg (Expr.smartMul e1102) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1107_8 : e1107.diff ⟨8, by decide⟩ = e13118 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_8) (congrArg (Expr.smartMul e1106) derivative_168_8)).trans (by with_unfolding_all rfl)

theorem derivative_1108_8 : e1108.diff ⟨8, by decide⟩ = e13119 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_8) (congrArg (Expr.smartMul e1102) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1109_8 : e1109.diff ⟨8, by decide⟩ = e13122 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_8) (congrArg (Expr.smartMul e1108) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_1110_8 : e1110.diff ⟨8, by decide⟩ = e13123 := (congrArg₂ Expr.smartAdd derivative_1109_8 derivative_1109_8).trans (by with_unfolding_all rfl)

theorem derivative_1111_8 : e1111.diff ⟨8, by decide⟩ = e13124 := (congrArg Expr.smartNeg derivative_1110_8).trans (by with_unfolding_all rfl)

theorem derivative_1112_8 : e1112.diff ⟨8, by decide⟩ = e13127 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_8) (congrArg (Expr.smartMul e1111) derivative_257_8)).trans (by with_unfolding_all rfl)

theorem derivative_1113_8 : e1113.diff ⟨8, by decide⟩ = e13130 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_8) (congrArg (Expr.smartMul e1112) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1114_8 : e1114.diff ⟨8, by decide⟩ = e13133 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_8) (congrArg (Expr.smartMul e1108) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1115_8 : e1115.diff ⟨8, by decide⟩ = e13134 := (congrArg₂ Expr.smartAdd derivative_1113_8 derivative_1114_8).trans (by with_unfolding_all rfl)

theorem derivative_1116_8 : e1116.diff ⟨8, by decide⟩ = e13137 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_8) (congrArg (Expr.smartMul e1115) derivative_172_8)).trans (by with_unfolding_all rfl)

theorem derivative_1117_8 : e1117.diff ⟨8, by decide⟩ = e13138 := (congrArg₂ Expr.smartAdd derivative_1107_8 derivative_1116_8).trans (by with_unfolding_all rfl)

theorem derivative_1118_8 : e1118.diff ⟨8, by decide⟩ = e13141 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_8) (congrArg (Expr.smartMul e1117) derivative_251_8)).trans (by with_unfolding_all rfl)

theorem derivative_1119_8 : e1119.diff ⟨8, by decide⟩ = e13144 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_8) (congrArg (Expr.smartMul e1118) derivative_179_8)).trans (by with_unfolding_all rfl)

theorem derivative_1120_8 : e1120.diff ⟨8, by decide⟩ = e13145 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_8) (congrArg (Expr.smartMul e1112) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_1121_8 : e1121.diff ⟨8, by decide⟩ = e13146 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_8) (congrArg (Expr.smartMul e1102) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_1122_8 : e1122.diff ⟨8, by decide⟩ = e13147 := (congrArg₂ Expr.smartAdd derivative_1120_8 derivative_1121_8).trans (by with_unfolding_all rfl)

theorem derivative_1123_8 : e1123.diff ⟨8, by decide⟩ = e13150 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_8) (congrArg (Expr.smartMul e1122) derivative_181_8)).trans (by with_unfolding_all rfl)

theorem derivative_1124_8 : e1124.diff ⟨8, by decide⟩ = e13151 := (congrArg₂ Expr.smartAdd derivative_1119_8 derivative_1123_8).trans (by with_unfolding_all rfl)

theorem derivative_1125_8 : e1125.diff ⟨8, by decide⟩ = e13152 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_8) (congrArg (Expr.smartMul e1124) derivative_186_8)).trans (by with_unfolding_all rfl)

theorem derivative_1126_8 : e1126.diff ⟨8, by decide⟩ = e13153 := (congrArg₂ Expr.smartAdd derivative_1105_8 derivative_1125_8).trans (by with_unfolding_all rfl)

theorem derivative_1127_8 : e1127.diff ⟨8, by decide⟩ = e13156 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_8) (congrArg (Expr.smartMul e1115) derivative_260_8)).trans (by with_unfolding_all rfl)

theorem derivative_1128_8 : e1128.diff ⟨8, by decide⟩ = e13159 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_8) (congrArg (Expr.smartMul e1127) derivative_176_8)).trans (by with_unfolding_all rfl)

theorem derivative_1129_8 : e1129.diff ⟨8, by decide⟩ = e13162 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_8) (congrArg (Expr.smartMul e1108) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1130_8 : e1130.diff ⟨8, by decide⟩ = e13165 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_8) (congrArg (Expr.smartMul e1112) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1131_8 : e1131.diff ⟨8, by decide⟩ = e13166 := (congrArg Expr.smartNeg derivative_1130_8).trans (by with_unfolding_all rfl)

theorem derivative_1132_8 : e1132.diff ⟨8, by decide⟩ = e13167 := (congrArg₂ Expr.smartAdd derivative_1129_8 derivative_1131_8).trans (by with_unfolding_all rfl)

theorem derivative_1133_8 : e1133.diff ⟨8, by decide⟩ = e13170 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_8) (congrArg (Expr.smartMul e1132) derivative_177_8)).trans (by with_unfolding_all rfl)

theorem derivative_1134_8 : e1134.diff ⟨8, by decide⟩ = e13171 := (congrArg₂ Expr.smartAdd derivative_1128_8 derivative_1133_8).trans (by with_unfolding_all rfl)

theorem derivative_1135_8 : e1135.diff ⟨8, by decide⟩ = e13172 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_8) (congrArg (Expr.smartMul e1134) derivative_188_8)).trans (by with_unfolding_all rfl)

theorem derivative_1136_8 : e1136.diff ⟨8, by decide⟩ = e13173 := (congrArg₂ Expr.smartAdd derivative_1126_8 derivative_1135_8).trans (by with_unfolding_all rfl)

theorem derivative_1101_9 : e1101.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_9 derivative_149_9).trans (by with_unfolding_all rfl)

theorem derivative_1102_9 : e1102.diff ⟨9, by decide⟩ = e13174 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_9) (congrArg (Expr.smartMul e1101) derivative_243_9)).trans (by with_unfolding_all rfl)

theorem derivative_1103_9 : e1103.diff ⟨9, by decide⟩ = e13177 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_9) (congrArg (Expr.smartMul e1102) derivative_241_9)).trans (by with_unfolding_all rfl)

theorem derivative_1104_9 : e1104.diff ⟨9, by decide⟩ = e13180 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_9) (congrArg (Expr.smartMul e1103) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_1105_9 : e1105.diff ⟨9, by decide⟩ = e13183 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_9) (congrArg (Expr.smartMul e1104) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1106_9 : e1106.diff ⟨9, by decide⟩ = e13184 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_9) (congrArg (Expr.smartMul e1102) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1107_9 : e1107.diff ⟨9, by decide⟩ = e13187 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_9) (congrArg (Expr.smartMul e1106) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_1108_9 : e1108.diff ⟨9, by decide⟩ = e13188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_9) (congrArg (Expr.smartMul e1102) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1109_9 : e1109.diff ⟨9, by decide⟩ = e13191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_9) (congrArg (Expr.smartMul e1108) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_1110_9 : e1110.diff ⟨9, by decide⟩ = e13192 := (congrArg₂ Expr.smartAdd derivative_1109_9 derivative_1109_9).trans (by with_unfolding_all rfl)

theorem derivative_1111_9 : e1111.diff ⟨9, by decide⟩ = e13193 := (congrArg Expr.smartNeg derivative_1110_9).trans (by with_unfolding_all rfl)

theorem derivative_1112_9 : e1112.diff ⟨9, by decide⟩ = e13196 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_9) (congrArg (Expr.smartMul e1111) derivative_257_9)).trans (by with_unfolding_all rfl)

theorem derivative_1113_9 : e1113.diff ⟨9, by decide⟩ = e13197 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_9) (congrArg (Expr.smartMul e1112) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1114_9 : e1114.diff ⟨9, by decide⟩ = e13198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_9) (congrArg (Expr.smartMul e1108) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1115_9 : e1115.diff ⟨9, by decide⟩ = e13199 := (congrArg₂ Expr.smartAdd derivative_1113_9 derivative_1114_9).trans (by with_unfolding_all rfl)

theorem derivative_1116_9 : e1116.diff ⟨9, by decide⟩ = e13202 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_9) (congrArg (Expr.smartMul e1115) derivative_172_9)).trans (by with_unfolding_all rfl)

theorem derivative_1117_9 : e1117.diff ⟨9, by decide⟩ = e13203 := (congrArg₂ Expr.smartAdd derivative_1107_9 derivative_1116_9).trans (by with_unfolding_all rfl)

theorem derivative_1118_9 : e1118.diff ⟨9, by decide⟩ = e13206 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_9) (congrArg (Expr.smartMul e1117) derivative_251_9)).trans (by with_unfolding_all rfl)

theorem derivative_1119_9 : e1119.diff ⟨9, by decide⟩ = e13209 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_9) (congrArg (Expr.smartMul e1118) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_1120_9 : e1120.diff ⟨9, by decide⟩ = e13212 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_9) (congrArg (Expr.smartMul e1112) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_1121_9 : e1121.diff ⟨9, by decide⟩ = e13215 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_9) (congrArg (Expr.smartMul e1102) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_1122_9 : e1122.diff ⟨9, by decide⟩ = e13216 := (congrArg₂ Expr.smartAdd derivative_1120_9 derivative_1121_9).trans (by with_unfolding_all rfl)

theorem derivative_1123_9 : e1123.diff ⟨9, by decide⟩ = e13219 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_9) (congrArg (Expr.smartMul e1122) derivative_181_9)).trans (by with_unfolding_all rfl)

theorem derivative_1124_9 : e1124.diff ⟨9, by decide⟩ = e13220 := (congrArg₂ Expr.smartAdd derivative_1119_9 derivative_1123_9).trans (by with_unfolding_all rfl)

theorem derivative_1125_9 : e1125.diff ⟨9, by decide⟩ = e13223 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_9) (congrArg (Expr.smartMul e1124) derivative_186_9)).trans (by with_unfolding_all rfl)

theorem derivative_1126_9 : e1126.diff ⟨9, by decide⟩ = e13224 := (congrArg₂ Expr.smartAdd derivative_1105_9 derivative_1125_9).trans (by with_unfolding_all rfl)

theorem derivative_1127_9 : e1127.diff ⟨9, by decide⟩ = e13227 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_9) (congrArg (Expr.smartMul e1115) derivative_260_9)).trans (by with_unfolding_all rfl)

theorem derivative_1128_9 : e1128.diff ⟨9, by decide⟩ = e13230 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_9) (congrArg (Expr.smartMul e1127) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_1129_9 : e1129.diff ⟨9, by decide⟩ = e13231 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_9) (congrArg (Expr.smartMul e1108) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1130_9 : e1130.diff ⟨9, by decide⟩ = e13232 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_9) (congrArg (Expr.smartMul e1112) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1131_9 : e1131.diff ⟨9, by decide⟩ = e13233 := (congrArg Expr.smartNeg derivative_1130_9).trans (by with_unfolding_all rfl)

theorem derivative_1132_9 : e1132.diff ⟨9, by decide⟩ = e13234 := (congrArg₂ Expr.smartAdd derivative_1129_9 derivative_1131_9).trans (by with_unfolding_all rfl)

theorem derivative_1133_9 : e1133.diff ⟨9, by decide⟩ = e13237 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_9) (congrArg (Expr.smartMul e1132) derivative_177_9)).trans (by with_unfolding_all rfl)

theorem derivative_1134_9 : e1134.diff ⟨9, by decide⟩ = e13238 := (congrArg₂ Expr.smartAdd derivative_1128_9 derivative_1133_9).trans (by with_unfolding_all rfl)

theorem derivative_1135_9 : e1135.diff ⟨9, by decide⟩ = e13239 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_9) (congrArg (Expr.smartMul e1134) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_1136_9 : e1136.diff ⟨9, by decide⟩ = e13240 := (congrArg₂ Expr.smartAdd derivative_1126_9 derivative_1135_9).trans (by with_unfolding_all rfl)

theorem derivative_1101_10 : e1101.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_10 derivative_149_10).trans (by with_unfolding_all rfl)

theorem derivative_1102_10 : e1102.diff ⟨10, by decide⟩ = e13241 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_10) (congrArg (Expr.smartMul e1101) derivative_243_10)).trans (by with_unfolding_all rfl)

theorem derivative_1103_10 : e1103.diff ⟨10, by decide⟩ = e13244 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_10) (congrArg (Expr.smartMul e1102) derivative_241_10)).trans (by with_unfolding_all rfl)

theorem derivative_1104_10 : e1104.diff ⟨10, by decide⟩ = e13247 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_10) (congrArg (Expr.smartMul e1103) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_1105_10 : e1105.diff ⟨10, by decide⟩ = e13250 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_10) (congrArg (Expr.smartMul e1104) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1106_10 : e1106.diff ⟨10, by decide⟩ = e13251 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_10) (congrArg (Expr.smartMul e1102) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1107_10 : e1107.diff ⟨10, by decide⟩ = e13254 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_10) (congrArg (Expr.smartMul e1106) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_1108_10 : e1108.diff ⟨10, by decide⟩ = e13255 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_10) (congrArg (Expr.smartMul e1102) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1109_10 : e1109.diff ⟨10, by decide⟩ = e13258 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_10) (congrArg (Expr.smartMul e1108) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_1110_10 : e1110.diff ⟨10, by decide⟩ = e13259 := (congrArg₂ Expr.smartAdd derivative_1109_10 derivative_1109_10).trans (by with_unfolding_all rfl)

theorem derivative_1111_10 : e1111.diff ⟨10, by decide⟩ = e13260 := (congrArg Expr.smartNeg derivative_1110_10).trans (by with_unfolding_all rfl)

theorem derivative_1112_10 : e1112.diff ⟨10, by decide⟩ = e13263 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_10) (congrArg (Expr.smartMul e1111) derivative_257_10)).trans (by with_unfolding_all rfl)

theorem derivative_1113_10 : e1113.diff ⟨10, by decide⟩ = e13264 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_10) (congrArg (Expr.smartMul e1112) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1114_10 : e1114.diff ⟨10, by decide⟩ = e13265 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_10) (congrArg (Expr.smartMul e1108) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1115_10 : e1115.diff ⟨10, by decide⟩ = e13266 := (congrArg₂ Expr.smartAdd derivative_1113_10 derivative_1114_10).trans (by with_unfolding_all rfl)

theorem derivative_1116_10 : e1116.diff ⟨10, by decide⟩ = e13269 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_10) (congrArg (Expr.smartMul e1115) derivative_172_10)).trans (by with_unfolding_all rfl)

theorem derivative_1117_10 : e1117.diff ⟨10, by decide⟩ = e13270 := (congrArg₂ Expr.smartAdd derivative_1107_10 derivative_1116_10).trans (by with_unfolding_all rfl)

theorem derivative_1118_10 : e1118.diff ⟨10, by decide⟩ = e13273 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_10) (congrArg (Expr.smartMul e1117) derivative_251_10)).trans (by with_unfolding_all rfl)

theorem derivative_1119_10 : e1119.diff ⟨10, by decide⟩ = e13276 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_10) (congrArg (Expr.smartMul e1118) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_1120_10 : e1120.diff ⟨10, by decide⟩ = e13279 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_10) (congrArg (Expr.smartMul e1112) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_1121_10 : e1121.diff ⟨10, by decide⟩ = e13282 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_10) (congrArg (Expr.smartMul e1102) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_1122_10 : e1122.diff ⟨10, by decide⟩ = e13283 := (congrArg₂ Expr.smartAdd derivative_1120_10 derivative_1121_10).trans (by with_unfolding_all rfl)

theorem derivative_1123_10 : e1123.diff ⟨10, by decide⟩ = e13286 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_10) (congrArg (Expr.smartMul e1122) derivative_181_10)).trans (by with_unfolding_all rfl)

theorem derivative_1124_10 : e1124.diff ⟨10, by decide⟩ = e13287 := (congrArg₂ Expr.smartAdd derivative_1119_10 derivative_1123_10).trans (by with_unfolding_all rfl)

theorem derivative_1125_10 : e1125.diff ⟨10, by decide⟩ = e13290 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_10) (congrArg (Expr.smartMul e1124) derivative_186_10)).trans (by with_unfolding_all rfl)

theorem derivative_1126_10 : e1126.diff ⟨10, by decide⟩ = e13291 := (congrArg₂ Expr.smartAdd derivative_1105_10 derivative_1125_10).trans (by with_unfolding_all rfl)

theorem derivative_1127_10 : e1127.diff ⟨10, by decide⟩ = e13294 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_10) (congrArg (Expr.smartMul e1115) derivative_260_10)).trans (by with_unfolding_all rfl)

theorem derivative_1128_10 : e1128.diff ⟨10, by decide⟩ = e13297 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_10) (congrArg (Expr.smartMul e1127) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_1129_10 : e1129.diff ⟨10, by decide⟩ = e13298 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_10) (congrArg (Expr.smartMul e1108) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1130_10 : e1130.diff ⟨10, by decide⟩ = e13299 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_10) (congrArg (Expr.smartMul e1112) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1131_10 : e1131.diff ⟨10, by decide⟩ = e13300 := (congrArg Expr.smartNeg derivative_1130_10).trans (by with_unfolding_all rfl)

theorem derivative_1132_10 : e1132.diff ⟨10, by decide⟩ = e13301 := (congrArg₂ Expr.smartAdd derivative_1129_10 derivative_1131_10).trans (by with_unfolding_all rfl)

theorem derivative_1133_10 : e1133.diff ⟨10, by decide⟩ = e13304 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_10) (congrArg (Expr.smartMul e1132) derivative_177_10)).trans (by with_unfolding_all rfl)

theorem derivative_1134_10 : e1134.diff ⟨10, by decide⟩ = e13305 := (congrArg₂ Expr.smartAdd derivative_1128_10 derivative_1133_10).trans (by with_unfolding_all rfl)

theorem derivative_1135_10 : e1135.diff ⟨10, by decide⟩ = e13306 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_10) (congrArg (Expr.smartMul e1134) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_1136_10 : e1136.diff ⟨10, by decide⟩ = e13307 := (congrArg₂ Expr.smartAdd derivative_1126_10 derivative_1135_10).trans (by with_unfolding_all rfl)

theorem derivative_1101_11 : e1101.diff ⟨11, by decide⟩ = e10607 := (congrArg₂ Expr.smartAdd derivative_149_11 derivative_149_11).trans (by with_unfolding_all rfl)

theorem derivative_1102_11 : e1102.diff ⟨11, by decide⟩ = e13310 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_11) (congrArg (Expr.smartMul e1101) derivative_243_11)).trans (by with_unfolding_all rfl)

theorem derivative_1103_11 : e1103.diff ⟨11, by decide⟩ = e13313 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_11) (congrArg (Expr.smartMul e1102) derivative_241_11)).trans (by with_unfolding_all rfl)

theorem derivative_1104_11 : e1104.diff ⟨11, by decide⟩ = e13314 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_11) (congrArg (Expr.smartMul e1103) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_1105_11 : e1105.diff ⟨11, by decide⟩ = e13317 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_11) (congrArg (Expr.smartMul e1104) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1106_11 : e1106.diff ⟨11, by decide⟩ = e13318 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_11) (congrArg (Expr.smartMul e1102) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1107_11 : e1107.diff ⟨11, by decide⟩ = e13321 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_11) (congrArg (Expr.smartMul e1106) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_1108_11 : e1108.diff ⟨11, by decide⟩ = e13322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_11) (congrArg (Expr.smartMul e1102) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1109_11 : e1109.diff ⟨11, by decide⟩ = e13325 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_11) (congrArg (Expr.smartMul e1108) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_1110_11 : e1110.diff ⟨11, by decide⟩ = e13326 := (congrArg₂ Expr.smartAdd derivative_1109_11 derivative_1109_11).trans (by with_unfolding_all rfl)

theorem derivative_1111_11 : e1111.diff ⟨11, by decide⟩ = e13327 := (congrArg Expr.smartNeg derivative_1110_11).trans (by with_unfolding_all rfl)

theorem derivative_1112_11 : e1112.diff ⟨11, by decide⟩ = e13330 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_11) (congrArg (Expr.smartMul e1111) derivative_257_11)).trans (by with_unfolding_all rfl)

theorem derivative_1113_11 : e1113.diff ⟨11, by decide⟩ = e13331 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_11) (congrArg (Expr.smartMul e1112) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1114_11 : e1114.diff ⟨11, by decide⟩ = e13332 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_11) (congrArg (Expr.smartMul e1108) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1115_11 : e1115.diff ⟨11, by decide⟩ = e13333 := (congrArg₂ Expr.smartAdd derivative_1113_11 derivative_1114_11).trans (by with_unfolding_all rfl)

theorem derivative_1116_11 : e1116.diff ⟨11, by decide⟩ = e13336 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_11) (congrArg (Expr.smartMul e1115) derivative_172_11)).trans (by with_unfolding_all rfl)

theorem derivative_1117_11 : e1117.diff ⟨11, by decide⟩ = e13337 := (congrArg₂ Expr.smartAdd derivative_1107_11 derivative_1116_11).trans (by with_unfolding_all rfl)

theorem derivative_1118_11 : e1118.diff ⟨11, by decide⟩ = e13340 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_11) (congrArg (Expr.smartMul e1117) derivative_251_11)).trans (by with_unfolding_all rfl)

theorem derivative_1119_11 : e1119.diff ⟨11, by decide⟩ = e13343 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_11) (congrArg (Expr.smartMul e1118) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_1120_11 : e1120.diff ⟨11, by decide⟩ = e13346 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_11) (congrArg (Expr.smartMul e1112) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_1121_11 : e1121.diff ⟨11, by decide⟩ = e13349 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_11) (congrArg (Expr.smartMul e1102) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_1122_11 : e1122.diff ⟨11, by decide⟩ = e13350 := (congrArg₂ Expr.smartAdd derivative_1120_11 derivative_1121_11).trans (by with_unfolding_all rfl)

theorem derivative_1123_11 : e1123.diff ⟨11, by decide⟩ = e13353 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_11) (congrArg (Expr.smartMul e1122) derivative_181_11)).trans (by with_unfolding_all rfl)

theorem derivative_1124_11 : e1124.diff ⟨11, by decide⟩ = e13354 := (congrArg₂ Expr.smartAdd derivative_1119_11 derivative_1123_11).trans (by with_unfolding_all rfl)

theorem derivative_1125_11 : e1125.diff ⟨11, by decide⟩ = e13357 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_11) (congrArg (Expr.smartMul e1124) derivative_186_11)).trans (by with_unfolding_all rfl)

theorem derivative_1126_11 : e1126.diff ⟨11, by decide⟩ = e13358 := (congrArg₂ Expr.smartAdd derivative_1105_11 derivative_1125_11).trans (by with_unfolding_all rfl)

theorem derivative_1127_11 : e1127.diff ⟨11, by decide⟩ = e13361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_11) (congrArg (Expr.smartMul e1115) derivative_260_11)).trans (by with_unfolding_all rfl)

theorem derivative_1128_11 : e1128.diff ⟨11, by decide⟩ = e13364 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_11) (congrArg (Expr.smartMul e1127) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_1129_11 : e1129.diff ⟨11, by decide⟩ = e13365 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_11) (congrArg (Expr.smartMul e1108) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1130_11 : e1130.diff ⟨11, by decide⟩ = e13366 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_11) (congrArg (Expr.smartMul e1112) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1131_11 : e1131.diff ⟨11, by decide⟩ = e13367 := (congrArg Expr.smartNeg derivative_1130_11).trans (by with_unfolding_all rfl)

theorem derivative_1132_11 : e1132.diff ⟨11, by decide⟩ = e13368 := (congrArg₂ Expr.smartAdd derivative_1129_11 derivative_1131_11).trans (by with_unfolding_all rfl)

theorem derivative_1133_11 : e1133.diff ⟨11, by decide⟩ = e13371 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_11) (congrArg (Expr.smartMul e1132) derivative_177_11)).trans (by with_unfolding_all rfl)

theorem derivative_1134_11 : e1134.diff ⟨11, by decide⟩ = e13372 := (congrArg₂ Expr.smartAdd derivative_1128_11 derivative_1133_11).trans (by with_unfolding_all rfl)

theorem derivative_1135_11 : e1135.diff ⟨11, by decide⟩ = e13373 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_11) (congrArg (Expr.smartMul e1134) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_1136_11 : e1136.diff ⟨11, by decide⟩ = e13374 := (congrArg₂ Expr.smartAdd derivative_1126_11 derivative_1135_11).trans (by with_unfolding_all rfl)

theorem derivative_1101_12 : e1101.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_12 derivative_149_12).trans (by with_unfolding_all rfl)

theorem derivative_1102_12 : e1102.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_12) (congrArg (Expr.smartMul e1101) derivative_243_12)).trans (by with_unfolding_all rfl)

theorem derivative_1103_12 : e1103.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_12) (congrArg (Expr.smartMul e1102) derivative_241_12)).trans (by with_unfolding_all rfl)

theorem derivative_1104_12 : e1104.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_12) (congrArg (Expr.smartMul e1103) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_1105_12 : e1105.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_12) (congrArg (Expr.smartMul e1104) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1106_12 : e1106.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_12) (congrArg (Expr.smartMul e1102) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1107_12 : e1107.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_12) (congrArg (Expr.smartMul e1106) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_1108_12 : e1108.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_12) (congrArg (Expr.smartMul e1102) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1109_12 : e1109.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_12) (congrArg (Expr.smartMul e1108) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_1110_12 : e1110.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1109_12 derivative_1109_12).trans (by with_unfolding_all rfl)

theorem derivative_1111_12 : e1111.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1110_12).trans (by with_unfolding_all rfl)

theorem derivative_1112_12 : e1112.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_12) (congrArg (Expr.smartMul e1111) derivative_257_12)).trans (by with_unfolding_all rfl)

theorem derivative_1113_12 : e1113.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_12) (congrArg (Expr.smartMul e1112) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1114_12 : e1114.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_12) (congrArg (Expr.smartMul e1108) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1115_12 : e1115.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1113_12 derivative_1114_12).trans (by with_unfolding_all rfl)

theorem derivative_1116_12 : e1116.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_12) (congrArg (Expr.smartMul e1115) derivative_172_12)).trans (by with_unfolding_all rfl)

theorem derivative_1117_12 : e1117.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1107_12 derivative_1116_12).trans (by with_unfolding_all rfl)

theorem derivative_1118_12 : e1118.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_12) (congrArg (Expr.smartMul e1117) derivative_251_12)).trans (by with_unfolding_all rfl)

theorem derivative_1119_12 : e1119.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_12) (congrArg (Expr.smartMul e1118) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_1120_12 : e1120.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_12) (congrArg (Expr.smartMul e1112) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_1121_12 : e1121.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_12) (congrArg (Expr.smartMul e1102) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_1122_12 : e1122.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1120_12 derivative_1121_12).trans (by with_unfolding_all rfl)

theorem derivative_1123_12 : e1123.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_12) (congrArg (Expr.smartMul e1122) derivative_181_12)).trans (by with_unfolding_all rfl)

theorem derivative_1124_12 : e1124.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1119_12 derivative_1123_12).trans (by with_unfolding_all rfl)

theorem derivative_1125_12 : e1125.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_12) (congrArg (Expr.smartMul e1124) derivative_186_12)).trans (by with_unfolding_all rfl)

theorem derivative_1126_12 : e1126.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1105_12 derivative_1125_12).trans (by with_unfolding_all rfl)

theorem derivative_1127_12 : e1127.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_12) (congrArg (Expr.smartMul e1115) derivative_260_12)).trans (by with_unfolding_all rfl)

theorem derivative_1128_12 : e1128.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_12) (congrArg (Expr.smartMul e1127) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_1129_12 : e1129.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_12) (congrArg (Expr.smartMul e1108) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1130_12 : e1130.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_12) (congrArg (Expr.smartMul e1112) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1131_12 : e1131.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1130_12).trans (by with_unfolding_all rfl)

theorem derivative_1132_12 : e1132.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_12 derivative_1131_12).trans (by with_unfolding_all rfl)

theorem derivative_1133_12 : e1133.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_12) (congrArg (Expr.smartMul e1132) derivative_177_12)).trans (by with_unfolding_all rfl)

theorem derivative_1134_12 : e1134.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1128_12 derivative_1133_12).trans (by with_unfolding_all rfl)

theorem derivative_1135_12 : e1135.diff ⟨12, by decide⟩ = e1134 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_12) (congrArg (Expr.smartMul e1134) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_1136_12 : e1136.diff ⟨12, by decide⟩ = e1134 := (congrArg₂ Expr.smartAdd derivative_1126_12 derivative_1135_12).trans (by with_unfolding_all rfl)

theorem derivative_1101_13 : e1101.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_13 derivative_149_13).trans (by with_unfolding_all rfl)

theorem derivative_1102_13 : e1102.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_13) (congrArg (Expr.smartMul e1101) derivative_243_13)).trans (by with_unfolding_all rfl)

theorem derivative_1103_13 : e1103.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_13) (congrArg (Expr.smartMul e1102) derivative_241_13)).trans (by with_unfolding_all rfl)

theorem derivative_1104_13 : e1104.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_13) (congrArg (Expr.smartMul e1103) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_1105_13 : e1105.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_13) (congrArg (Expr.smartMul e1104) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1106_13 : e1106.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_13) (congrArg (Expr.smartMul e1102) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1107_13 : e1107.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_13) (congrArg (Expr.smartMul e1106) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_1108_13 : e1108.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_13) (congrArg (Expr.smartMul e1102) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1109_13 : e1109.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_13) (congrArg (Expr.smartMul e1108) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_1110_13 : e1110.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1109_13 derivative_1109_13).trans (by with_unfolding_all rfl)

theorem derivative_1111_13 : e1111.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1110_13).trans (by with_unfolding_all rfl)

theorem derivative_1112_13 : e1112.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_13) (congrArg (Expr.smartMul e1111) derivative_257_13)).trans (by with_unfolding_all rfl)

theorem derivative_1113_13 : e1113.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_13) (congrArg (Expr.smartMul e1112) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1114_13 : e1114.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_13) (congrArg (Expr.smartMul e1108) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1115_13 : e1115.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1113_13 derivative_1114_13).trans (by with_unfolding_all rfl)

theorem derivative_1116_13 : e1116.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_13) (congrArg (Expr.smartMul e1115) derivative_172_13)).trans (by with_unfolding_all rfl)

theorem derivative_1117_13 : e1117.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1107_13 derivative_1116_13).trans (by with_unfolding_all rfl)

theorem derivative_1118_13 : e1118.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_13) (congrArg (Expr.smartMul e1117) derivative_251_13)).trans (by with_unfolding_all rfl)

theorem derivative_1119_13 : e1119.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_13) (congrArg (Expr.smartMul e1118) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_1120_13 : e1120.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_13) (congrArg (Expr.smartMul e1112) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_1121_13 : e1121.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_13) (congrArg (Expr.smartMul e1102) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_1122_13 : e1122.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1120_13 derivative_1121_13).trans (by with_unfolding_all rfl)

theorem derivative_1123_13 : e1123.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_13) (congrArg (Expr.smartMul e1122) derivative_181_13)).trans (by with_unfolding_all rfl)

theorem derivative_1124_13 : e1124.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1119_13 derivative_1123_13).trans (by with_unfolding_all rfl)

theorem derivative_1125_13 : e1125.diff ⟨13, by decide⟩ = e13375 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_13) (congrArg (Expr.smartMul e1124) derivative_186_13)).trans (by with_unfolding_all rfl)

theorem derivative_1126_13 : e1126.diff ⟨13, by decide⟩ = e13375 := (congrArg₂ Expr.smartAdd derivative_1105_13 derivative_1125_13).trans (by with_unfolding_all rfl)

theorem derivative_1127_13 : e1127.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_13) (congrArg (Expr.smartMul e1115) derivative_260_13)).trans (by with_unfolding_all rfl)

theorem derivative_1128_13 : e1128.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_13) (congrArg (Expr.smartMul e1127) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_1129_13 : e1129.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_13) (congrArg (Expr.smartMul e1108) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1130_13 : e1130.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_13) (congrArg (Expr.smartMul e1112) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1131_13 : e1131.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1130_13).trans (by with_unfolding_all rfl)

theorem derivative_1132_13 : e1132.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_13 derivative_1131_13).trans (by with_unfolding_all rfl)

theorem derivative_1133_13 : e1133.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_13) (congrArg (Expr.smartMul e1132) derivative_177_13)).trans (by with_unfolding_all rfl)

theorem derivative_1134_13 : e1134.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1128_13 derivative_1133_13).trans (by with_unfolding_all rfl)

theorem derivative_1135_13 : e1135.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_13) (congrArg (Expr.smartMul e1134) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_1136_13 : e1136.diff ⟨13, by decide⟩ = e13375 := (congrArg₂ Expr.smartAdd derivative_1126_13 derivative_1135_13).trans (by with_unfolding_all rfl)

theorem derivative_1101_14 : e1101.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_14 derivative_149_14).trans (by with_unfolding_all rfl)

theorem derivative_1102_14 : e1102.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_14) (congrArg (Expr.smartMul e1101) derivative_243_14)).trans (by with_unfolding_all rfl)

theorem derivative_1103_14 : e1103.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_14) (congrArg (Expr.smartMul e1102) derivative_241_14)).trans (by with_unfolding_all rfl)

theorem derivative_1104_14 : e1104.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_14) (congrArg (Expr.smartMul e1103) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_1105_14 : e1105.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_14) (congrArg (Expr.smartMul e1104) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1106_14 : e1106.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_14) (congrArg (Expr.smartMul e1102) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1107_14 : e1107.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_14) (congrArg (Expr.smartMul e1106) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_1108_14 : e1108.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_14) (congrArg (Expr.smartMul e1102) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1109_14 : e1109.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_14) (congrArg (Expr.smartMul e1108) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_1110_14 : e1110.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1109_14 derivative_1109_14).trans (by with_unfolding_all rfl)

theorem derivative_1111_14 : e1111.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1110_14).trans (by with_unfolding_all rfl)

theorem derivative_1112_14 : e1112.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_14) (congrArg (Expr.smartMul e1111) derivative_257_14)).trans (by with_unfolding_all rfl)

theorem derivative_1113_14 : e1113.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_14) (congrArg (Expr.smartMul e1112) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1114_14 : e1114.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_14) (congrArg (Expr.smartMul e1108) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1115_14 : e1115.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1113_14 derivative_1114_14).trans (by with_unfolding_all rfl)

theorem derivative_1116_14 : e1116.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_14) (congrArg (Expr.smartMul e1115) derivative_172_14)).trans (by with_unfolding_all rfl)

theorem derivative_1117_14 : e1117.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1107_14 derivative_1116_14).trans (by with_unfolding_all rfl)

theorem derivative_1118_14 : e1118.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_14) (congrArg (Expr.smartMul e1117) derivative_251_14)).trans (by with_unfolding_all rfl)

theorem derivative_1119_14 : e1119.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_14) (congrArg (Expr.smartMul e1118) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_1120_14 : e1120.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_14) (congrArg (Expr.smartMul e1112) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_1121_14 : e1121.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_14) (congrArg (Expr.smartMul e1102) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_1122_14 : e1122.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1120_14 derivative_1121_14).trans (by with_unfolding_all rfl)

theorem derivative_1123_14 : e1123.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_14) (congrArg (Expr.smartMul e1122) derivative_181_14)).trans (by with_unfolding_all rfl)

theorem derivative_1124_14 : e1124.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1119_14 derivative_1123_14).trans (by with_unfolding_all rfl)

theorem derivative_1125_14 : e1125.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_14) (congrArg (Expr.smartMul e1124) derivative_186_14)).trans (by with_unfolding_all rfl)

theorem derivative_1126_14 : e1126.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1105_14 derivative_1125_14).trans (by with_unfolding_all rfl)

theorem derivative_1127_14 : e1127.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_14) (congrArg (Expr.smartMul e1115) derivative_260_14)).trans (by with_unfolding_all rfl)

theorem derivative_1128_14 : e1128.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_14) (congrArg (Expr.smartMul e1127) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_1129_14 : e1129.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_14) (congrArg (Expr.smartMul e1108) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1130_14 : e1130.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_14) (congrArg (Expr.smartMul e1112) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1131_14 : e1131.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1130_14).trans (by with_unfolding_all rfl)

theorem derivative_1132_14 : e1132.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_14 derivative_1131_14).trans (by with_unfolding_all rfl)

theorem derivative_1133_14 : e1133.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_14) (congrArg (Expr.smartMul e1132) derivative_177_14)).trans (by with_unfolding_all rfl)

theorem derivative_1134_14 : e1134.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1128_14 derivative_1133_14).trans (by with_unfolding_all rfl)

theorem derivative_1135_14 : e1135.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_14) (congrArg (Expr.smartMul e1134) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_1136_14 : e1136.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1126_14 derivative_1135_14).trans (by with_unfolding_all rfl)

theorem derivative_1101_15 : e1101.diff ⟨15, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_15 derivative_149_15).trans (by with_unfolding_all rfl)

theorem derivative_1102_15 : e1102.diff ⟨15, by decide⟩ = e13376 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_15) (congrArg (Expr.smartMul e1101) derivative_243_15)).trans (by with_unfolding_all rfl)

theorem derivative_1103_15 : e1103.diff ⟨15, by decide⟩ = e13379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_15) (congrArg (Expr.smartMul e1102) derivative_241_15)).trans (by with_unfolding_all rfl)

theorem derivative_1104_15 : e1104.diff ⟨15, by decide⟩ = e13382 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_15) (congrArg (Expr.smartMul e1103) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_1105_15 : e1105.diff ⟨15, by decide⟩ = e13385 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_15) (congrArg (Expr.smartMul e1104) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1106_15 : e1106.diff ⟨15, by decide⟩ = e13386 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_15) (congrArg (Expr.smartMul e1102) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1107_15 : e1107.diff ⟨15, by decide⟩ = e13389 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_15) (congrArg (Expr.smartMul e1106) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_1108_15 : e1108.diff ⟨15, by decide⟩ = e13390 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_15) (congrArg (Expr.smartMul e1102) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1109_15 : e1109.diff ⟨15, by decide⟩ = e13393 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_15) (congrArg (Expr.smartMul e1108) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_1110_15 : e1110.diff ⟨15, by decide⟩ = e13394 := (congrArg₂ Expr.smartAdd derivative_1109_15 derivative_1109_15).trans (by with_unfolding_all rfl)

theorem derivative_1111_15 : e1111.diff ⟨15, by decide⟩ = e13395 := (congrArg Expr.smartNeg derivative_1110_15).trans (by with_unfolding_all rfl)

theorem derivative_1112_15 : e1112.diff ⟨15, by decide⟩ = e13398 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_15) (congrArg (Expr.smartMul e1111) derivative_257_15)).trans (by with_unfolding_all rfl)

theorem derivative_1113_15 : e1113.diff ⟨15, by decide⟩ = e13399 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_15) (congrArg (Expr.smartMul e1112) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1114_15 : e1114.diff ⟨15, by decide⟩ = e13400 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_15) (congrArg (Expr.smartMul e1108) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1115_15 : e1115.diff ⟨15, by decide⟩ = e13401 := (congrArg₂ Expr.smartAdd derivative_1113_15 derivative_1114_15).trans (by with_unfolding_all rfl)

theorem derivative_1116_15 : e1116.diff ⟨15, by decide⟩ = e13404 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_15) (congrArg (Expr.smartMul e1115) derivative_172_15)).trans (by with_unfolding_all rfl)

theorem derivative_1117_15 : e1117.diff ⟨15, by decide⟩ = e13405 := (congrArg₂ Expr.smartAdd derivative_1107_15 derivative_1116_15).trans (by with_unfolding_all rfl)

theorem derivative_1118_15 : e1118.diff ⟨15, by decide⟩ = e13408 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_15) (congrArg (Expr.smartMul e1117) derivative_251_15)).trans (by with_unfolding_all rfl)

theorem derivative_1119_15 : e1119.diff ⟨15, by decide⟩ = e13411 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_15) (congrArg (Expr.smartMul e1118) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_1120_15 : e1120.diff ⟨15, by decide⟩ = e13414 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_15) (congrArg (Expr.smartMul e1112) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_1121_15 : e1121.diff ⟨15, by decide⟩ = e13417 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_15) (congrArg (Expr.smartMul e1102) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_1122_15 : e1122.diff ⟨15, by decide⟩ = e13418 := (congrArg₂ Expr.smartAdd derivative_1120_15 derivative_1121_15).trans (by with_unfolding_all rfl)

theorem derivative_1123_15 : e1123.diff ⟨15, by decide⟩ = e13421 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_15) (congrArg (Expr.smartMul e1122) derivative_181_15)).trans (by with_unfolding_all rfl)

theorem derivative_1124_15 : e1124.diff ⟨15, by decide⟩ = e13422 := (congrArg₂ Expr.smartAdd derivative_1119_15 derivative_1123_15).trans (by with_unfolding_all rfl)

theorem derivative_1125_15 : e1125.diff ⟨15, by decide⟩ = e13425 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_15) (congrArg (Expr.smartMul e1124) derivative_186_15)).trans (by with_unfolding_all rfl)

theorem derivative_1126_15 : e1126.diff ⟨15, by decide⟩ = e13426 := (congrArg₂ Expr.smartAdd derivative_1105_15 derivative_1125_15).trans (by with_unfolding_all rfl)

theorem derivative_1127_15 : e1127.diff ⟨15, by decide⟩ = e13429 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_15) (congrArg (Expr.smartMul e1115) derivative_260_15)).trans (by with_unfolding_all rfl)

theorem derivative_1128_15 : e1128.diff ⟨15, by decide⟩ = e13432 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_15) (congrArg (Expr.smartMul e1127) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_1129_15 : e1129.diff ⟨15, by decide⟩ = e13433 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_15) (congrArg (Expr.smartMul e1108) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1130_15 : e1130.diff ⟨15, by decide⟩ = e13434 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_15) (congrArg (Expr.smartMul e1112) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1131_15 : e1131.diff ⟨15, by decide⟩ = e13435 := (congrArg Expr.smartNeg derivative_1130_15).trans (by with_unfolding_all rfl)

theorem derivative_1132_15 : e1132.diff ⟨15, by decide⟩ = e13436 := (congrArg₂ Expr.smartAdd derivative_1129_15 derivative_1131_15).trans (by with_unfolding_all rfl)

theorem derivative_1133_15 : e1133.diff ⟨15, by decide⟩ = e13439 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_15) (congrArg (Expr.smartMul e1132) derivative_177_15)).trans (by with_unfolding_all rfl)

theorem derivative_1134_15 : e1134.diff ⟨15, by decide⟩ = e13440 := (congrArg₂ Expr.smartAdd derivative_1128_15 derivative_1133_15).trans (by with_unfolding_all rfl)

theorem derivative_1135_15 : e1135.diff ⟨15, by decide⟩ = e13441 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_15) (congrArg (Expr.smartMul e1134) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_1136_15 : e1136.diff ⟨15, by decide⟩ = e13442 := (congrArg₂ Expr.smartAdd derivative_1126_15 derivative_1135_15).trans (by with_unfolding_all rfl)

theorem derivative_1101_16 : e1101.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_16 derivative_149_16).trans (by with_unfolding_all rfl)

theorem derivative_1102_16 : e1102.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_16) (congrArg (Expr.smartMul e1101) derivative_243_16)).trans (by with_unfolding_all rfl)

theorem derivative_1103_16 : e1103.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_16) (congrArg (Expr.smartMul e1102) derivative_241_16)).trans (by with_unfolding_all rfl)

theorem derivative_1104_16 : e1104.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_16) (congrArg (Expr.smartMul e1103) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_1105_16 : e1105.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_16) (congrArg (Expr.smartMul e1104) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1106_16 : e1106.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_16) (congrArg (Expr.smartMul e1102) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1107_16 : e1107.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_16) (congrArg (Expr.smartMul e1106) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_1108_16 : e1108.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_16) (congrArg (Expr.smartMul e1102) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1109_16 : e1109.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_16) (congrArg (Expr.smartMul e1108) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_1110_16 : e1110.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1109_16 derivative_1109_16).trans (by with_unfolding_all rfl)

theorem derivative_1111_16 : e1111.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1110_16).trans (by with_unfolding_all rfl)

theorem derivative_1112_16 : e1112.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_16) (congrArg (Expr.smartMul e1111) derivative_257_16)).trans (by with_unfolding_all rfl)

theorem derivative_1113_16 : e1113.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_16) (congrArg (Expr.smartMul e1112) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1114_16 : e1114.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_16) (congrArg (Expr.smartMul e1108) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1115_16 : e1115.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1113_16 derivative_1114_16).trans (by with_unfolding_all rfl)

theorem derivative_1116_16 : e1116.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_16) (congrArg (Expr.smartMul e1115) derivative_172_16)).trans (by with_unfolding_all rfl)

theorem derivative_1117_16 : e1117.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1107_16 derivative_1116_16).trans (by with_unfolding_all rfl)

theorem derivative_1118_16 : e1118.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_16) (congrArg (Expr.smartMul e1117) derivative_251_16)).trans (by with_unfolding_all rfl)

theorem derivative_1119_16 : e1119.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_16) (congrArg (Expr.smartMul e1118) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_1120_16 : e1120.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_16) (congrArg (Expr.smartMul e1112) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_1121_16 : e1121.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_16) (congrArg (Expr.smartMul e1102) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_1122_16 : e1122.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1120_16 derivative_1121_16).trans (by with_unfolding_all rfl)

theorem derivative_1123_16 : e1123.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_16) (congrArg (Expr.smartMul e1122) derivative_181_16)).trans (by with_unfolding_all rfl)

theorem derivative_1124_16 : e1124.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1119_16 derivative_1123_16).trans (by with_unfolding_all rfl)

theorem derivative_1125_16 : e1125.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_16) (congrArg (Expr.smartMul e1124) derivative_186_16)).trans (by with_unfolding_all rfl)

theorem derivative_1126_16 : e1126.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1105_16 derivative_1125_16).trans (by with_unfolding_all rfl)

theorem derivative_1127_16 : e1127.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_16) (congrArg (Expr.smartMul e1115) derivative_260_16)).trans (by with_unfolding_all rfl)

theorem derivative_1128_16 : e1128.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_16) (congrArg (Expr.smartMul e1127) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_1129_16 : e1129.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_16) (congrArg (Expr.smartMul e1108) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1130_16 : e1130.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_16) (congrArg (Expr.smartMul e1112) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1131_16 : e1131.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1130_16).trans (by with_unfolding_all rfl)

theorem derivative_1132_16 : e1132.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_16 derivative_1131_16).trans (by with_unfolding_all rfl)

theorem derivative_1133_16 : e1133.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_16) (congrArg (Expr.smartMul e1132) derivative_177_16)).trans (by with_unfolding_all rfl)

theorem derivative_1134_16 : e1134.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1128_16 derivative_1133_16).trans (by with_unfolding_all rfl)

theorem derivative_1135_16 : e1135.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_16) (congrArg (Expr.smartMul e1134) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_1136_16 : e1136.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1126_16 derivative_1135_16).trans (by with_unfolding_all rfl)

theorem derivative_1101_17 : e1101.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_149_17 derivative_149_17).trans (by with_unfolding_all rfl)

theorem derivative_1102_17 : e1102.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1101_17) (congrArg (Expr.smartMul e1101) derivative_243_17)).trans (by with_unfolding_all rfl)

theorem derivative_1103_17 : e1103.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1102_17) (congrArg (Expr.smartMul e1102) derivative_241_17)).trans (by with_unfolding_all rfl)

theorem derivative_1104_17 : e1104.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1103_17) (congrArg (Expr.smartMul e1103) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_1105_17 : e1105.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1104_17) (congrArg (Expr.smartMul e1104) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_1106_17 : e1106.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1102_17) (congrArg (Expr.smartMul e1102) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1107_17 : e1107.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1106_17) (congrArg (Expr.smartMul e1106) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_1108_17 : e1108.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1102_17) (congrArg (Expr.smartMul e1102) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1109_17 : e1109.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1108_17) (congrArg (Expr.smartMul e1108) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_1110_17 : e1110.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1109_17 derivative_1109_17).trans (by with_unfolding_all rfl)

theorem derivative_1111_17 : e1111.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1110_17).trans (by with_unfolding_all rfl)

theorem derivative_1112_17 : e1112.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1111_17) (congrArg (Expr.smartMul e1111) derivative_257_17)).trans (by with_unfolding_all rfl)

theorem derivative_1113_17 : e1113.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1112_17) (congrArg (Expr.smartMul e1112) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1114_17 : e1114.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1108_17) (congrArg (Expr.smartMul e1108) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1115_17 : e1115.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1113_17 derivative_1114_17).trans (by with_unfolding_all rfl)

theorem derivative_1116_17 : e1116.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1115_17) (congrArg (Expr.smartMul e1115) derivative_172_17)).trans (by with_unfolding_all rfl)

theorem derivative_1117_17 : e1117.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1107_17 derivative_1116_17).trans (by with_unfolding_all rfl)

theorem derivative_1118_17 : e1118.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1117_17) (congrArg (Expr.smartMul e1117) derivative_251_17)).trans (by with_unfolding_all rfl)

theorem derivative_1119_17 : e1119.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1118_17) (congrArg (Expr.smartMul e1118) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_1120_17 : e1120.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1112_17) (congrArg (Expr.smartMul e1112) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_1121_17 : e1121.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1102_17) (congrArg (Expr.smartMul e1102) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_1122_17 : e1122.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1120_17 derivative_1121_17).trans (by with_unfolding_all rfl)

theorem derivative_1123_17 : e1123.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1122_17) (congrArg (Expr.smartMul e1122) derivative_181_17)).trans (by with_unfolding_all rfl)

theorem derivative_1124_17 : e1124.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1119_17 derivative_1123_17).trans (by with_unfolding_all rfl)

theorem derivative_1125_17 : e1125.diff ⟨17, by decide⟩ = e13443 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1124_17) (congrArg (Expr.smartMul e1124) derivative_186_17)).trans (by with_unfolding_all rfl)

theorem derivative_1126_17 : e1126.diff ⟨17, by decide⟩ = e13443 := (congrArg₂ Expr.smartAdd derivative_1105_17 derivative_1125_17).trans (by with_unfolding_all rfl)

theorem derivative_1127_17 : e1127.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1115_17) (congrArg (Expr.smartMul e1115) derivative_260_17)).trans (by with_unfolding_all rfl)

theorem derivative_1128_17 : e1128.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1127_17) (congrArg (Expr.smartMul e1127) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_1129_17 : e1129.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1108_17) (congrArg (Expr.smartMul e1108) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1130_17 : e1130.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1112_17) (congrArg (Expr.smartMul e1112) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1131_17 : e1131.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1130_17).trans (by with_unfolding_all rfl)

theorem derivative_1132_17 : e1132.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1129_17 derivative_1131_17).trans (by with_unfolding_all rfl)

theorem derivative_1133_17 : e1133.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1132_17) (congrArg (Expr.smartMul e1132) derivative_177_17)).trans (by with_unfolding_all rfl)

theorem derivative_1134_17 : e1134.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1128_17 derivative_1133_17).trans (by with_unfolding_all rfl)

theorem derivative_1135_17 : e1135.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1134_17) (congrArg (Expr.smartMul e1134) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_1136_17 : e1136.diff ⟨17, by decide⟩ = e13443 := (congrArg₂ Expr.smartAdd derivative_1126_17 derivative_1135_17).trans (by with_unfolding_all rfl)

theorem derivative_1137_0 : e1137.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_0) (congrArg (Expr.smartMul e62) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1138_0 : e1138.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_0 derivative_121_0).trans (by with_unfolding_all rfl)

theorem derivative_1139_0 : e1139.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_0) (congrArg (Expr.smartMul e1138) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1137_1 : e1137.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_1) (congrArg (Expr.smartMul e62) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1138_1 : e1138.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_1 derivative_121_1).trans (by with_unfolding_all rfl)

theorem derivative_1139_1 : e1139.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_1) (congrArg (Expr.smartMul e1138) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1137_2 : e1137.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_2) (congrArg (Expr.smartMul e62) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1138_2 : e1138.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_2 derivative_121_2).trans (by with_unfolding_all rfl)

theorem derivative_1139_2 : e1139.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_2) (congrArg (Expr.smartMul e1138) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1137_3 : e1137.diff ⟨3, by decide⟩ = e13445 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_3) (congrArg (Expr.smartMul e62) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1138_3 : e1138.diff ⟨3, by decide⟩ = e13446 := (congrArg₂ Expr.smartAdd derivative_1137_3 derivative_121_3).trans (by with_unfolding_all rfl)

theorem derivative_1139_3 : e1139.diff ⟨3, by decide⟩ = e13449 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_3) (congrArg (Expr.smartMul e1138) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1137_4 : e1137.diff ⟨4, by decide⟩ = e13450 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_4) (congrArg (Expr.smartMul e62) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1138_4 : e1138.diff ⟨4, by decide⟩ = e13451 := (congrArg₂ Expr.smartAdd derivative_1137_4 derivative_121_4).trans (by with_unfolding_all rfl)

theorem derivative_1139_4 : e1139.diff ⟨4, by decide⟩ = e13454 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_4) (congrArg (Expr.smartMul e1138) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1137_5 : e1137.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_5) (congrArg (Expr.smartMul e62) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1138_5 : e1138.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_5 derivative_121_5).trans (by with_unfolding_all rfl)

theorem derivative_1139_5 : e1139.diff ⟨5, by decide⟩ = e13455 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_5) (congrArg (Expr.smartMul e1138) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1137_6 : e1137.diff ⟨6, by decide⟩ = e13457 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_6) (congrArg (Expr.smartMul e62) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1138_6 : e1138.diff ⟨6, by decide⟩ = e13458 := (congrArg₂ Expr.smartAdd derivative_1137_6 derivative_121_6).trans (by with_unfolding_all rfl)

theorem derivative_1139_6 : e1139.diff ⟨6, by decide⟩ = e13461 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_6) (congrArg (Expr.smartMul e1138) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1137_7 : e1137.diff ⟨7, by decide⟩ = e13462 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_7) (congrArg (Expr.smartMul e62) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1138_7 : e1138.diff ⟨7, by decide⟩ = e13463 := (congrArg₂ Expr.smartAdd derivative_1137_7 derivative_121_7).trans (by with_unfolding_all rfl)

theorem derivative_1139_7 : e1139.diff ⟨7, by decide⟩ = e13466 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_7) (congrArg (Expr.smartMul e1138) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1137_8 : e1137.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_8) (congrArg (Expr.smartMul e62) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1138_8 : e1138.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_8 derivative_121_8).trans (by with_unfolding_all rfl)

theorem derivative_1139_8 : e1139.diff ⟨8, by decide⟩ = e13467 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_8) (congrArg (Expr.smartMul e1138) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1137_9 : e1137.diff ⟨9, by decide⟩ = e13469 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_9) (congrArg (Expr.smartMul e62) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1138_9 : e1138.diff ⟨9, by decide⟩ = e13470 := (congrArg₂ Expr.smartAdd derivative_1137_9 derivative_121_9).trans (by with_unfolding_all rfl)

theorem derivative_1139_9 : e1139.diff ⟨9, by decide⟩ = e13473 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_9) (congrArg (Expr.smartMul e1138) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1137_10 : e1137.diff ⟨10, by decide⟩ = e13474 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_10) (congrArg (Expr.smartMul e62) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1138_10 : e1138.diff ⟨10, by decide⟩ = e13475 := (congrArg₂ Expr.smartAdd derivative_1137_10 derivative_121_10).trans (by with_unfolding_all rfl)

theorem derivative_1139_10 : e1139.diff ⟨10, by decide⟩ = e13478 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_10) (congrArg (Expr.smartMul e1138) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1137_11 : e1137.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_11) (congrArg (Expr.smartMul e62) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1138_11 : e1138.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_11 derivative_121_11).trans (by with_unfolding_all rfl)

theorem derivative_1139_11 : e1139.diff ⟨11, by decide⟩ = e13479 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_11) (congrArg (Expr.smartMul e1138) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1137_12 : e1137.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_12) (congrArg (Expr.smartMul e62) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1138_12 : e1138.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_12 derivative_121_12).trans (by with_unfolding_all rfl)

theorem derivative_1139_12 : e1139.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_12) (congrArg (Expr.smartMul e1138) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1137_13 : e1137.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_13) (congrArg (Expr.smartMul e62) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1138_13 : e1138.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_13 derivative_121_13).trans (by with_unfolding_all rfl)

theorem derivative_1139_13 : e1139.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_13) (congrArg (Expr.smartMul e1138) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1137_14 : e1137.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_14) (congrArg (Expr.smartMul e62) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1138_14 : e1138.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_14 derivative_121_14).trans (by with_unfolding_all rfl)

theorem derivative_1139_14 : e1139.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_14) (congrArg (Expr.smartMul e1138) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1137_15 : e1137.diff ⟨15, by decide⟩ = e13482 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_15) (congrArg (Expr.smartMul e62) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1138_15 : e1138.diff ⟨15, by decide⟩ = e13483 := (congrArg₂ Expr.smartAdd derivative_1137_15 derivative_121_15).trans (by with_unfolding_all rfl)

theorem derivative_1139_15 : e1139.diff ⟨15, by decide⟩ = e13486 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_15) (congrArg (Expr.smartMul e1138) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1137_16 : e1137.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_16) (congrArg (Expr.smartMul e62) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1138_16 : e1138.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_16 derivative_121_16).trans (by with_unfolding_all rfl)

theorem derivative_1139_16 : e1139.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_16) (congrArg (Expr.smartMul e1138) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1137_17 : e1137.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_62_17) (congrArg (Expr.smartMul e62) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1138_17 : e1138.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1137_17 derivative_121_17).trans (by with_unfolding_all rfl)

theorem derivative_1139_17 : e1139.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1138_17) (congrArg (Expr.smartMul e1138) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_194_0 : e194.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_0).trans (by with_unfolding_all rfl)

theorem derivative_1140_0 : e1140.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_0) (congrArg (Expr.smartMul e2) derivative_194_0)).trans (by with_unfolding_all rfl)

theorem derivative_191_0 : e191.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_0) (congrArg (Expr.smartMul e6) derivative_6_0)).trans (by with_unfolding_all rfl)

theorem derivative_192_0 : e192.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_0).trans (by with_unfolding_all rfl)

theorem derivative_193_0 : e193.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_0).trans (by with_unfolding_all rfl)

theorem derivative_1141_0 : e1141.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_0) (congrArg (Expr.smartMul e1140) derivative_193_0)).trans (by with_unfolding_all rfl)

theorem derivative_1142_0 : e1142.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_0) (congrArg (Expr.smartMul e1141) derivative_5_0)).trans (by with_unfolding_all rfl)

theorem derivative_1143_0 : e1143.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_0) (congrArg (Expr.smartMul e2) derivative_6_0)).trans (by with_unfolding_all rfl)

theorem derivative_1144_0 : e1144.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_0) (congrArg (Expr.smartMul e1143) derivative_7_0)).trans (by with_unfolding_all rfl)

theorem derivative_1145_0 : e1145.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_0 derivative_1144_0).trans (by with_unfolding_all rfl)

theorem derivative_1146_0 : e1146.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_0) (congrArg (Expr.smartMul e1145) derivative_10_0)).trans (by with_unfolding_all rfl)

theorem derivative_1147_0 : e1147.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_0) (congrArg (Expr.smartMul e1145) derivative_8_0)).trans (by with_unfolding_all rfl)

theorem derivative_1148_0 : e1148.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_0 derivative_1147_0).trans (by with_unfolding_all rfl)

theorem derivative_203_0 : e203.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_0) (congrArg (Expr.smartMul e30) derivative_13_0)).trans (by with_unfolding_all rfl)

theorem derivative_204_0 : e204.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_0).trans (by with_unfolding_all rfl)

theorem derivative_1149_0 : e1149.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_0) (congrArg (Expr.smartMul e1148) derivative_204_0)).trans (by with_unfolding_all rfl)

theorem derivative_200_0 : e200.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_0) (congrArg (Expr.smartMul e30) derivative_30_0)).trans (by with_unfolding_all rfl)

theorem derivative_201_0 : e201.diff ⟨0, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_0).trans (by with_unfolding_all rfl)

theorem derivative_202_0 : e202.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_0).trans (by with_unfolding_all rfl)

theorem derivative_1150_0 : e1150.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_0) (congrArg (Expr.smartMul e1149) derivative_202_0)).trans (by with_unfolding_all rfl)

theorem derivative_1151_0 : e1151.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_0) (congrArg (Expr.smartMul e1150) derivative_8_0)).trans (by with_unfolding_all rfl)

theorem derivative_1152_0 : e1152.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_0) (congrArg (Expr.smartMul e1145) derivative_31_0)).trans (by with_unfolding_all rfl)

theorem derivative_1153_0 : e1153.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_0 derivative_1152_0).trans (by with_unfolding_all rfl)

theorem derivative_1154_0 : e1154.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_0) (congrArg (Expr.smartMul e1153) derivative_32_0)).trans (by with_unfolding_all rfl)

theorem derivative_1155_0 : e1155.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_0 derivative_1154_0).trans (by with_unfolding_all rfl)

theorem derivative_1156_0 : e1156.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_0).trans (by with_unfolding_all rfl)

theorem derivative_1157_0 : e1157.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_0) (congrArg (Expr.smartMul e1156) derivative_199_0)).trans (by with_unfolding_all rfl)

theorem derivative_1158_0 : e1158.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_0) (congrArg (Expr.smartMul e1157) derivative_197_0)).trans (by with_unfolding_all rfl)

theorem derivative_1159_0 : e1159.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_0) (congrArg (Expr.smartMul e1158) derivative_68_0)).trans (by with_unfolding_all rfl)

theorem derivative_1160_0 : e1160.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_0) (congrArg (Expr.smartMul e1153) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1161_0 : e1161.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_0) (congrArg (Expr.smartMul e1160) derivative_69_0)).trans (by with_unfolding_all rfl)

theorem derivative_1162_0 : e1162.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_0 derivative_1161_0).trans (by with_unfolding_all rfl)

theorem derivative_1163_0 : e1163.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_0 derivative_1162_0).trans (by with_unfolding_all rfl)

theorem derivative_1164_0 : e1164.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_0) (congrArg (Expr.smartMul e1163) derivative_66_0)).trans (by with_unfolding_all rfl)

theorem derivative_1165_0 : e1165.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_0) (congrArg (Expr.smartMul e1157) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1166_0 : e1166.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_0) (congrArg (Expr.smartMul e1153) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1167_0 : e1167.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_0).trans (by with_unfolding_all rfl)

theorem derivative_1168_0 : e1168.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_0 derivative_1167_0).trans (by with_unfolding_all rfl)

theorem derivative_1169_0 : e1169.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_0) (congrArg (Expr.smartMul e1168) derivative_52_0)).trans (by with_unfolding_all rfl)

theorem derivative_1170_0 : e1170.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_0) (congrArg (Expr.smartMul e1153) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1171_0 : e1171.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_0) (congrArg (Expr.smartMul e1157) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1172_0 : e1172.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_0 derivative_1171_0).trans (by with_unfolding_all rfl)

theorem derivative_1173_0 : e1173.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_0) (congrArg (Expr.smartMul e1172) derivative_45_0)).trans (by with_unfolding_all rfl)

theorem derivative_1174_0 : e1174.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_0 derivative_1173_0).trans (by with_unfolding_all rfl)

theorem derivative_1175_0 : e1175.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_0).trans (by with_unfolding_all rfl)

theorem derivative_1176_0 : e1176.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_0) (congrArg (Expr.smartMul e1175) derivative_213_0)).trans (by with_unfolding_all rfl)

theorem derivative_1177_0 : e1177.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_0) (congrArg (Expr.smartMul e1176) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1178_0 : e1178.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_0) (congrArg (Expr.smartMul e1172) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1179_0 : e1179.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_0 derivative_1178_0).trans (by with_unfolding_all rfl)

theorem derivative_1180_0 : e1180.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_0) (congrArg (Expr.smartMul e1179) derivative_56_0)).trans (by with_unfolding_all rfl)

theorem derivative_1181_0 : e1181.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_0 derivative_1180_0).trans (by with_unfolding_all rfl)

theorem derivative_1182_0 : e1182.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_0) (congrArg (Expr.smartMul e1181) derivative_207_0)).trans (by with_unfolding_all rfl)

theorem derivative_1183_0 : e1183.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_0) (congrArg (Expr.smartMul e1182) derivative_63_0)).trans (by with_unfolding_all rfl)

theorem derivative_1184_0 : e1184.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_0) (congrArg (Expr.smartMul e1176) derivative_38_0)).trans (by with_unfolding_all rfl)

theorem derivative_1185_0 : e1185.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_0) (congrArg (Expr.smartMul e1157) derivative_49_0)).trans (by with_unfolding_all rfl)

theorem derivative_1186_0 : e1186.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_0 derivative_1185_0).trans (by with_unfolding_all rfl)

theorem derivative_1187_0 : e1187.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_0) (congrArg (Expr.smartMul e1186) derivative_65_0)).trans (by with_unfolding_all rfl)

theorem derivative_1188_0 : e1188.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_0 derivative_1187_0).trans (by with_unfolding_all rfl)

theorem derivative_1189_0 : e1189.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_0) (congrArg (Expr.smartMul e1188) derivative_71_0)).trans (by with_unfolding_all rfl)

theorem derivative_1190_0 : e1190.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_0 derivative_1189_0).trans (by with_unfolding_all rfl)

theorem derivative_1191_0 : e1191.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_0) (congrArg (Expr.smartMul e1179) derivative_216_0)).trans (by with_unfolding_all rfl)

theorem derivative_1192_0 : e1192.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_0) (congrArg (Expr.smartMul e1191) derivative_60_0)).trans (by with_unfolding_all rfl)

theorem derivative_1193_0 : e1193.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_0) (congrArg (Expr.smartMul e1172) derivative_42_0)).trans (by with_unfolding_all rfl)

theorem derivative_1194_0 : e1194.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_0) (congrArg (Expr.smartMul e1176) derivative_26_0)).trans (by with_unfolding_all rfl)

theorem derivative_1195_0 : e1195.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_0).trans (by with_unfolding_all rfl)

theorem derivative_1196_0 : e1196.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_0 derivative_1195_0).trans (by with_unfolding_all rfl)

theorem derivative_1197_0 : e1197.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_0) (congrArg (Expr.smartMul e1196) derivative_61_0)).trans (by with_unfolding_all rfl)

theorem derivative_1198_0 : e1198.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_0 derivative_1197_0).trans (by with_unfolding_all rfl)

theorem derivative_1199_0 : e1199.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_0) (congrArg (Expr.smartMul e1198) derivative_73_0)).trans (by with_unfolding_all rfl)

theorem derivative_1200_0 : e1200.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_0 derivative_1199_0).trans (by with_unfolding_all rfl)

theorem derivative_1201_0 : e1201.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_0) (congrArg (Expr.smartMul e1198) derivative_62_0)).trans (by with_unfolding_all rfl)

theorem derivative_1202_0 : e1202.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_0 derivative_1201_0).trans (by with_unfolding_all rfl)

theorem derivative_1203_0 : e1203.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_0) (congrArg (Expr.smartMul e1202) derivative_226_0)).trans (by with_unfolding_all rfl)

theorem derivative_1204_0 : e1204.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_0) (congrArg (Expr.smartMul e1203) derivative_224_0)).trans (by with_unfolding_all rfl)

theorem derivative_1205_0 : e1205.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_0) (congrArg (Expr.smartMul e1204) derivative_62_0)).trans (by with_unfolding_all rfl)

theorem derivative_1206_0 : e1206.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_0) (congrArg (Expr.smartMul e1198) derivative_90_0)).trans (by with_unfolding_all rfl)

theorem derivative_1207_0 : e1207.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_0 derivative_1206_0).trans (by with_unfolding_all rfl)

theorem derivative_1208_0 : e1208.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_0) (congrArg (Expr.smartMul e1207) derivative_91_0)).trans (by with_unfolding_all rfl)

theorem derivative_1209_0 : e1209.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_0 derivative_1208_0).trans (by with_unfolding_all rfl)

theorem derivative_1210_0 : e1210.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_0).trans (by with_unfolding_all rfl)

theorem derivative_1211_0 : e1211.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_0) (congrArg (Expr.smartMul e1210) derivative_221_0)).trans (by with_unfolding_all rfl)

theorem derivative_1212_0 : e1212.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_0) (congrArg (Expr.smartMul e1211) derivative_219_0)).trans (by with_unfolding_all rfl)

theorem derivative_1213_0 : e1213.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_0) (congrArg (Expr.smartMul e1212) derivative_126_0)).trans (by with_unfolding_all rfl)

theorem derivative_1214_0 : e1214.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_0) (congrArg (Expr.smartMul e1207) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1215_0 : e1215.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_0) (congrArg (Expr.smartMul e1214) derivative_127_0)).trans (by with_unfolding_all rfl)

theorem derivative_1216_0 : e1216.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_0 derivative_1215_0).trans (by with_unfolding_all rfl)

theorem derivative_1217_0 : e1217.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_0 derivative_1216_0).trans (by with_unfolding_all rfl)

theorem derivative_1218_0 : e1218.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_0) (congrArg (Expr.smartMul e1217) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1219_0 : e1219.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_0) (congrArg (Expr.smartMul e1211) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1220_0 : e1220.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_0) (congrArg (Expr.smartMul e1207) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1221_0 : e1221.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_0).trans (by with_unfolding_all rfl)

theorem derivative_1222_0 : e1222.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_0 derivative_1221_0).trans (by with_unfolding_all rfl)

theorem derivative_1223_0 : e1223.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_0) (congrArg (Expr.smartMul e1222) derivative_111_0)).trans (by with_unfolding_all rfl)

theorem derivative_1224_0 : e1224.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_0) (congrArg (Expr.smartMul e1207) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1225_0 : e1225.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_0) (congrArg (Expr.smartMul e1211) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1226_0 : e1226.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_0 derivative_1225_0).trans (by with_unfolding_all rfl)

theorem derivative_1227_0 : e1227.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_0) (congrArg (Expr.smartMul e1226) derivative_104_0)).trans (by with_unfolding_all rfl)

theorem derivative_1228_0 : e1228.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_0 derivative_1227_0).trans (by with_unfolding_all rfl)

theorem derivative_1229_0 : e1229.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_0).trans (by with_unfolding_all rfl)

theorem derivative_1230_0 : e1230.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_0) (congrArg (Expr.smartMul e1229) derivative_235_0)).trans (by with_unfolding_all rfl)

theorem derivative_1231_0 : e1231.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_0) (congrArg (Expr.smartMul e1230) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1232_0 : e1232.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_0) (congrArg (Expr.smartMul e1226) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1233_0 : e1233.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_0 derivative_1232_0).trans (by with_unfolding_all rfl)

theorem derivative_1234_0 : e1234.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_0) (congrArg (Expr.smartMul e1233) derivative_115_0)).trans (by with_unfolding_all rfl)

theorem derivative_1235_0 : e1235.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_0 derivative_1234_0).trans (by with_unfolding_all rfl)

theorem derivative_1236_0 : e1236.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_0) (congrArg (Expr.smartMul e1235) derivative_229_0)).trans (by with_unfolding_all rfl)

theorem derivative_1237_0 : e1237.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_0) (congrArg (Expr.smartMul e1236) derivative_122_0)).trans (by with_unfolding_all rfl)

theorem derivative_1238_0 : e1238.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_0) (congrArg (Expr.smartMul e1230) derivative_97_0)).trans (by with_unfolding_all rfl)

theorem derivative_1239_0 : e1239.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_0) (congrArg (Expr.smartMul e1211) derivative_108_0)).trans (by with_unfolding_all rfl)

theorem derivative_1240_0 : e1240.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_0 derivative_1239_0).trans (by with_unfolding_all rfl)

theorem derivative_1241_0 : e1241.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_0) (congrArg (Expr.smartMul e1240) derivative_124_0)).trans (by with_unfolding_all rfl)

theorem derivative_1242_0 : e1242.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_0 derivative_1241_0).trans (by with_unfolding_all rfl)

theorem derivative_1243_0 : e1243.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_0) (congrArg (Expr.smartMul e1242) derivative_129_0)).trans (by with_unfolding_all rfl)

theorem derivative_1244_0 : e1244.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_0 derivative_1243_0).trans (by with_unfolding_all rfl)

theorem derivative_1245_0 : e1245.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_0) (congrArg (Expr.smartMul e1233) derivative_238_0)).trans (by with_unfolding_all rfl)

theorem derivative_1246_0 : e1246.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_0) (congrArg (Expr.smartMul e1245) derivative_119_0)).trans (by with_unfolding_all rfl)

theorem derivative_1247_0 : e1247.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_0) (congrArg (Expr.smartMul e1226) derivative_101_0)).trans (by with_unfolding_all rfl)

theorem derivative_1248_0 : e1248.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_0) (congrArg (Expr.smartMul e1230) derivative_86_0)).trans (by with_unfolding_all rfl)

theorem derivative_1249_0 : e1249.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_0).trans (by with_unfolding_all rfl)

theorem derivative_1250_0 : e1250.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_0 derivative_1249_0).trans (by with_unfolding_all rfl)

theorem derivative_1251_0 : e1251.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_0) (congrArg (Expr.smartMul e1250) derivative_120_0)).trans (by with_unfolding_all rfl)

theorem derivative_1252_0 : e1252.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_0 derivative_1251_0).trans (by with_unfolding_all rfl)

theorem derivative_1253_0 : e1253.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_0) (congrArg (Expr.smartMul e1252) derivative_73_0)).trans (by with_unfolding_all rfl)

theorem derivative_1254_0 : e1254.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_0 derivative_1253_0).trans (by with_unfolding_all rfl)

theorem derivative_1255_0 : e1255.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_0) (congrArg (Expr.smartMul e1252) derivative_121_0)).trans (by with_unfolding_all rfl)

theorem derivative_1256_0 : e1256.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_0 derivative_1255_0).trans (by with_unfolding_all rfl)

theorem derivative_1257_0 : e1257.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_0) (congrArg (Expr.smartMul e1256) derivative_248_0)).trans (by with_unfolding_all rfl)

theorem derivative_1258_0 : e1258.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_0) (congrArg (Expr.smartMul e1257) derivative_246_0)).trans (by with_unfolding_all rfl)

theorem derivative_1259_0 : e1259.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_0) (congrArg (Expr.smartMul e1258) derivative_121_0)).trans (by with_unfolding_all rfl)

theorem derivative_1260_0 : e1260.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_0) (congrArg (Expr.smartMul e1252) derivative_147_0)).trans (by with_unfolding_all rfl)

theorem derivative_1261_0 : e1261.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_0 derivative_1260_0).trans (by with_unfolding_all rfl)

theorem derivative_1262_0 : e1262.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_0) (congrArg (Expr.smartMul e1261) derivative_148_0)).trans (by with_unfolding_all rfl)

theorem derivative_1263_0 : e1263.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_0 derivative_1262_0).trans (by with_unfolding_all rfl)

theorem derivative_1264_0 : e1264.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_0).trans (by with_unfolding_all rfl)

theorem derivative_1265_0 : e1265.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_0) (congrArg (Expr.smartMul e1264) derivative_243_0)).trans (by with_unfolding_all rfl)

theorem derivative_1266_0 : e1266.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_0) (congrArg (Expr.smartMul e1265) derivative_241_0)).trans (by with_unfolding_all rfl)

theorem derivative_1267_0 : e1267.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_0) (congrArg (Expr.smartMul e1266) derivative_183_0)).trans (by with_unfolding_all rfl)

theorem derivative_1268_0 : e1268.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_0) (congrArg (Expr.smartMul e1261) derivative_67_0)).trans (by with_unfolding_all rfl)

theorem derivative_1269_0 : e1269.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_0) (congrArg (Expr.smartMul e1268) derivative_184_0)).trans (by with_unfolding_all rfl)

theorem derivative_1270_0 : e1270.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_0 derivative_1269_0).trans (by with_unfolding_all rfl)

theorem derivative_1271_0 : e1271.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_0 derivative_1270_0).trans (by with_unfolding_all rfl)

theorem derivative_1272_0 : e1272.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_0) (congrArg (Expr.smartMul e1271) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1273_0 : e1273.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_0) (congrArg (Expr.smartMul e1265) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1274_0 : e1274.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_0) (congrArg (Expr.smartMul e1261) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1275_0 : e1275.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_0).trans (by with_unfolding_all rfl)

theorem derivative_1276_0 : e1276.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_0 derivative_1275_0).trans (by with_unfolding_all rfl)

theorem derivative_1277_0 : e1277.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_0) (congrArg (Expr.smartMul e1276) derivative_168_0)).trans (by with_unfolding_all rfl)

theorem derivative_1278_0 : e1278.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_0) (congrArg (Expr.smartMul e1261) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1279_0 : e1279.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_0) (congrArg (Expr.smartMul e1265) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1280_0 : e1280.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_0 derivative_1279_0).trans (by with_unfolding_all rfl)

theorem derivative_1281_0 : e1281.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_0) (congrArg (Expr.smartMul e1280) derivative_161_0)).trans (by with_unfolding_all rfl)

theorem derivative_1282_0 : e1282.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_0 derivative_1281_0).trans (by with_unfolding_all rfl)

theorem derivative_1283_0 : e1283.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_0).trans (by with_unfolding_all rfl)

theorem derivative_1284_0 : e1284.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_0) (congrArg (Expr.smartMul e1283) derivative_257_0)).trans (by with_unfolding_all rfl)

theorem derivative_1285_0 : e1285.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_0) (congrArg (Expr.smartMul e1284) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1286_0 : e1286.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_0) (congrArg (Expr.smartMul e1280) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1287_0 : e1287.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_0 derivative_1286_0).trans (by with_unfolding_all rfl)

theorem derivative_1288_0 : e1288.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_0) (congrArg (Expr.smartMul e1287) derivative_172_0)).trans (by with_unfolding_all rfl)

theorem derivative_1289_0 : e1289.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_0 derivative_1288_0).trans (by with_unfolding_all rfl)

theorem derivative_1290_0 : e1290.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_0) (congrArg (Expr.smartMul e1289) derivative_251_0)).trans (by with_unfolding_all rfl)

theorem derivative_1291_0 : e1291.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_0) (congrArg (Expr.smartMul e1290) derivative_179_0)).trans (by with_unfolding_all rfl)

theorem derivative_1292_0 : e1292.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_0) (congrArg (Expr.smartMul e1284) derivative_154_0)).trans (by with_unfolding_all rfl)

theorem derivative_1293_0 : e1293.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_0) (congrArg (Expr.smartMul e1265) derivative_165_0)).trans (by with_unfolding_all rfl)

theorem derivative_1294_0 : e1294.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_0 derivative_1293_0).trans (by with_unfolding_all rfl)

theorem derivative_1295_0 : e1295.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_0) (congrArg (Expr.smartMul e1294) derivative_181_0)).trans (by with_unfolding_all rfl)

theorem derivative_1296_0 : e1296.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_0 derivative_1295_0).trans (by with_unfolding_all rfl)

theorem derivative_1297_0 : e1297.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_0) (congrArg (Expr.smartMul e1296) derivative_186_0)).trans (by with_unfolding_all rfl)

theorem derivative_1298_0 : e1298.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_0 derivative_1297_0).trans (by with_unfolding_all rfl)

theorem derivative_1299_0 : e1299.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_0) (congrArg (Expr.smartMul e1287) derivative_260_0)).trans (by with_unfolding_all rfl)

theorem derivative_1300_0 : e1300.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_0) (congrArg (Expr.smartMul e1299) derivative_176_0)).trans (by with_unfolding_all rfl)

theorem derivative_1301_0 : e1301.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_0) (congrArg (Expr.smartMul e1280) derivative_158_0)).trans (by with_unfolding_all rfl)

theorem derivative_1302_0 : e1302.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_0) (congrArg (Expr.smartMul e1284) derivative_143_0)).trans (by with_unfolding_all rfl)

theorem derivative_1303_0 : e1303.diff ⟨0, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_0).trans (by with_unfolding_all rfl)

theorem derivative_1304_0 : e1304.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_0 derivative_1303_0).trans (by with_unfolding_all rfl)

theorem derivative_1305_0 : e1305.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_0) (congrArg (Expr.smartMul e1304) derivative_177_0)).trans (by with_unfolding_all rfl)

theorem derivative_1306_0 : e1306.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_0 derivative_1305_0).trans (by with_unfolding_all rfl)

theorem derivative_1307_0 : e1307.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_0) (congrArg (Expr.smartMul e1306) derivative_188_0)).trans (by with_unfolding_all rfl)

theorem derivative_1308_0 : e1308.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1298_0 derivative_1307_0).trans (by with_unfolding_all rfl)

theorem derivative_194_1 : e194.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_1).trans (by with_unfolding_all rfl)

theorem derivative_1140_1 : e1140.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_1) (congrArg (Expr.smartMul e2) derivative_194_1)).trans (by with_unfolding_all rfl)

theorem derivative_191_1 : e191.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_1) (congrArg (Expr.smartMul e6) derivative_6_1)).trans (by with_unfolding_all rfl)

theorem derivative_192_1 : e192.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_1).trans (by with_unfolding_all rfl)

theorem derivative_193_1 : e193.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_1).trans (by with_unfolding_all rfl)

theorem derivative_1141_1 : e1141.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_1) (congrArg (Expr.smartMul e1140) derivative_193_1)).trans (by with_unfolding_all rfl)

theorem derivative_1142_1 : e1142.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_1) (congrArg (Expr.smartMul e1141) derivative_5_1)).trans (by with_unfolding_all rfl)

theorem derivative_1143_1 : e1143.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_1) (congrArg (Expr.smartMul e2) derivative_6_1)).trans (by with_unfolding_all rfl)

theorem derivative_1144_1 : e1144.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_1) (congrArg (Expr.smartMul e1143) derivative_7_1)).trans (by with_unfolding_all rfl)

theorem derivative_1145_1 : e1145.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_1 derivative_1144_1).trans (by with_unfolding_all rfl)

theorem derivative_1146_1 : e1146.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_1) (congrArg (Expr.smartMul e1145) derivative_10_1)).trans (by with_unfolding_all rfl)

theorem derivative_1147_1 : e1147.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_1) (congrArg (Expr.smartMul e1145) derivative_8_1)).trans (by with_unfolding_all rfl)

theorem derivative_1148_1 : e1148.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_1 derivative_1147_1).trans (by with_unfolding_all rfl)

theorem derivative_203_1 : e203.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_1) (congrArg (Expr.smartMul e30) derivative_13_1)).trans (by with_unfolding_all rfl)

theorem derivative_204_1 : e204.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_1).trans (by with_unfolding_all rfl)

theorem derivative_1149_1 : e1149.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_1) (congrArg (Expr.smartMul e1148) derivative_204_1)).trans (by with_unfolding_all rfl)

theorem derivative_200_1 : e200.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_1) (congrArg (Expr.smartMul e30) derivative_30_1)).trans (by with_unfolding_all rfl)

theorem derivative_201_1 : e201.diff ⟨1, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_1).trans (by with_unfolding_all rfl)

theorem derivative_202_1 : e202.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_1).trans (by with_unfolding_all rfl)

theorem derivative_1150_1 : e1150.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_1) (congrArg (Expr.smartMul e1149) derivative_202_1)).trans (by with_unfolding_all rfl)

theorem derivative_1151_1 : e1151.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_1) (congrArg (Expr.smartMul e1150) derivative_8_1)).trans (by with_unfolding_all rfl)

theorem derivative_1152_1 : e1152.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_1) (congrArg (Expr.smartMul e1145) derivative_31_1)).trans (by with_unfolding_all rfl)

theorem derivative_1153_1 : e1153.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_1 derivative_1152_1).trans (by with_unfolding_all rfl)

theorem derivative_1154_1 : e1154.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_1) (congrArg (Expr.smartMul e1153) derivative_32_1)).trans (by with_unfolding_all rfl)

theorem derivative_1155_1 : e1155.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_1 derivative_1154_1).trans (by with_unfolding_all rfl)

theorem derivative_1156_1 : e1156.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_1).trans (by with_unfolding_all rfl)

theorem derivative_1157_1 : e1157.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_1) (congrArg (Expr.smartMul e1156) derivative_199_1)).trans (by with_unfolding_all rfl)

theorem derivative_1158_1 : e1158.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_1) (congrArg (Expr.smartMul e1157) derivative_197_1)).trans (by with_unfolding_all rfl)

theorem derivative_1159_1 : e1159.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_1) (congrArg (Expr.smartMul e1158) derivative_68_1)).trans (by with_unfolding_all rfl)

theorem derivative_1160_1 : e1160.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_1) (congrArg (Expr.smartMul e1153) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1161_1 : e1161.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_1) (congrArg (Expr.smartMul e1160) derivative_69_1)).trans (by with_unfolding_all rfl)

theorem derivative_1162_1 : e1162.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_1 derivative_1161_1).trans (by with_unfolding_all rfl)

theorem derivative_1163_1 : e1163.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_1 derivative_1162_1).trans (by with_unfolding_all rfl)

theorem derivative_1164_1 : e1164.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_1) (congrArg (Expr.smartMul e1163) derivative_66_1)).trans (by with_unfolding_all rfl)

theorem derivative_1165_1 : e1165.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_1) (congrArg (Expr.smartMul e1157) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1166_1 : e1166.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_1) (congrArg (Expr.smartMul e1153) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1167_1 : e1167.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_1).trans (by with_unfolding_all rfl)

theorem derivative_1168_1 : e1168.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_1 derivative_1167_1).trans (by with_unfolding_all rfl)

theorem derivative_1169_1 : e1169.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_1) (congrArg (Expr.smartMul e1168) derivative_52_1)).trans (by with_unfolding_all rfl)

theorem derivative_1170_1 : e1170.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_1) (congrArg (Expr.smartMul e1153) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1171_1 : e1171.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_1) (congrArg (Expr.smartMul e1157) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1172_1 : e1172.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_1 derivative_1171_1).trans (by with_unfolding_all rfl)

theorem derivative_1173_1 : e1173.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_1) (congrArg (Expr.smartMul e1172) derivative_45_1)).trans (by with_unfolding_all rfl)

theorem derivative_1174_1 : e1174.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_1 derivative_1173_1).trans (by with_unfolding_all rfl)

theorem derivative_1175_1 : e1175.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_1).trans (by with_unfolding_all rfl)

theorem derivative_1176_1 : e1176.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_1) (congrArg (Expr.smartMul e1175) derivative_213_1)).trans (by with_unfolding_all rfl)

theorem derivative_1177_1 : e1177.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_1) (congrArg (Expr.smartMul e1176) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1178_1 : e1178.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_1) (congrArg (Expr.smartMul e1172) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1179_1 : e1179.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_1 derivative_1178_1).trans (by with_unfolding_all rfl)

theorem derivative_1180_1 : e1180.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_1) (congrArg (Expr.smartMul e1179) derivative_56_1)).trans (by with_unfolding_all rfl)

theorem derivative_1181_1 : e1181.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_1 derivative_1180_1).trans (by with_unfolding_all rfl)

theorem derivative_1182_1 : e1182.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_1) (congrArg (Expr.smartMul e1181) derivative_207_1)).trans (by with_unfolding_all rfl)

theorem derivative_1183_1 : e1183.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_1) (congrArg (Expr.smartMul e1182) derivative_63_1)).trans (by with_unfolding_all rfl)

theorem derivative_1184_1 : e1184.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_1) (congrArg (Expr.smartMul e1176) derivative_38_1)).trans (by with_unfolding_all rfl)

theorem derivative_1185_1 : e1185.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_1) (congrArg (Expr.smartMul e1157) derivative_49_1)).trans (by with_unfolding_all rfl)

theorem derivative_1186_1 : e1186.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_1 derivative_1185_1).trans (by with_unfolding_all rfl)

theorem derivative_1187_1 : e1187.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_1) (congrArg (Expr.smartMul e1186) derivative_65_1)).trans (by with_unfolding_all rfl)

theorem derivative_1188_1 : e1188.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_1 derivative_1187_1).trans (by with_unfolding_all rfl)

theorem derivative_1189_1 : e1189.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_1) (congrArg (Expr.smartMul e1188) derivative_71_1)).trans (by with_unfolding_all rfl)

theorem derivative_1190_1 : e1190.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_1 derivative_1189_1).trans (by with_unfolding_all rfl)

theorem derivative_1191_1 : e1191.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_1) (congrArg (Expr.smartMul e1179) derivative_216_1)).trans (by with_unfolding_all rfl)

theorem derivative_1192_1 : e1192.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_1) (congrArg (Expr.smartMul e1191) derivative_60_1)).trans (by with_unfolding_all rfl)

theorem derivative_1193_1 : e1193.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_1) (congrArg (Expr.smartMul e1172) derivative_42_1)).trans (by with_unfolding_all rfl)

theorem derivative_1194_1 : e1194.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_1) (congrArg (Expr.smartMul e1176) derivative_26_1)).trans (by with_unfolding_all rfl)

theorem derivative_1195_1 : e1195.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_1).trans (by with_unfolding_all rfl)

theorem derivative_1196_1 : e1196.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_1 derivative_1195_1).trans (by with_unfolding_all rfl)

theorem derivative_1197_1 : e1197.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_1) (congrArg (Expr.smartMul e1196) derivative_61_1)).trans (by with_unfolding_all rfl)

theorem derivative_1198_1 : e1198.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_1 derivative_1197_1).trans (by with_unfolding_all rfl)

theorem derivative_1199_1 : e1199.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_1) (congrArg (Expr.smartMul e1198) derivative_73_1)).trans (by with_unfolding_all rfl)

theorem derivative_1200_1 : e1200.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_1 derivative_1199_1).trans (by with_unfolding_all rfl)

theorem derivative_1201_1 : e1201.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_1) (congrArg (Expr.smartMul e1198) derivative_62_1)).trans (by with_unfolding_all rfl)

theorem derivative_1202_1 : e1202.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_1 derivative_1201_1).trans (by with_unfolding_all rfl)

theorem derivative_1203_1 : e1203.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_1) (congrArg (Expr.smartMul e1202) derivative_226_1)).trans (by with_unfolding_all rfl)

theorem derivative_1204_1 : e1204.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_1) (congrArg (Expr.smartMul e1203) derivative_224_1)).trans (by with_unfolding_all rfl)

theorem derivative_1205_1 : e1205.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_1) (congrArg (Expr.smartMul e1204) derivative_62_1)).trans (by with_unfolding_all rfl)

theorem derivative_1206_1 : e1206.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_1) (congrArg (Expr.smartMul e1198) derivative_90_1)).trans (by with_unfolding_all rfl)

theorem derivative_1207_1 : e1207.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_1 derivative_1206_1).trans (by with_unfolding_all rfl)

theorem derivative_1208_1 : e1208.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_1) (congrArg (Expr.smartMul e1207) derivative_91_1)).trans (by with_unfolding_all rfl)

theorem derivative_1209_1 : e1209.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_1 derivative_1208_1).trans (by with_unfolding_all rfl)

theorem derivative_1210_1 : e1210.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_1).trans (by with_unfolding_all rfl)

theorem derivative_1211_1 : e1211.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_1) (congrArg (Expr.smartMul e1210) derivative_221_1)).trans (by with_unfolding_all rfl)

theorem derivative_1212_1 : e1212.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_1) (congrArg (Expr.smartMul e1211) derivative_219_1)).trans (by with_unfolding_all rfl)

theorem derivative_1213_1 : e1213.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_1) (congrArg (Expr.smartMul e1212) derivative_126_1)).trans (by with_unfolding_all rfl)

theorem derivative_1214_1 : e1214.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_1) (congrArg (Expr.smartMul e1207) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1215_1 : e1215.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_1) (congrArg (Expr.smartMul e1214) derivative_127_1)).trans (by with_unfolding_all rfl)

theorem derivative_1216_1 : e1216.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_1 derivative_1215_1).trans (by with_unfolding_all rfl)

theorem derivative_1217_1 : e1217.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_1 derivative_1216_1).trans (by with_unfolding_all rfl)

theorem derivative_1218_1 : e1218.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_1) (congrArg (Expr.smartMul e1217) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1219_1 : e1219.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_1) (congrArg (Expr.smartMul e1211) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1220_1 : e1220.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_1) (congrArg (Expr.smartMul e1207) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1221_1 : e1221.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_1).trans (by with_unfolding_all rfl)

theorem derivative_1222_1 : e1222.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_1 derivative_1221_1).trans (by with_unfolding_all rfl)

theorem derivative_1223_1 : e1223.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_1) (congrArg (Expr.smartMul e1222) derivative_111_1)).trans (by with_unfolding_all rfl)

theorem derivative_1224_1 : e1224.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_1) (congrArg (Expr.smartMul e1207) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1225_1 : e1225.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_1) (congrArg (Expr.smartMul e1211) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1226_1 : e1226.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_1 derivative_1225_1).trans (by with_unfolding_all rfl)

theorem derivative_1227_1 : e1227.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_1) (congrArg (Expr.smartMul e1226) derivative_104_1)).trans (by with_unfolding_all rfl)

theorem derivative_1228_1 : e1228.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_1 derivative_1227_1).trans (by with_unfolding_all rfl)

theorem derivative_1229_1 : e1229.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_1).trans (by with_unfolding_all rfl)

theorem derivative_1230_1 : e1230.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_1) (congrArg (Expr.smartMul e1229) derivative_235_1)).trans (by with_unfolding_all rfl)

theorem derivative_1231_1 : e1231.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_1) (congrArg (Expr.smartMul e1230) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1232_1 : e1232.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_1) (congrArg (Expr.smartMul e1226) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1233_1 : e1233.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_1 derivative_1232_1).trans (by with_unfolding_all rfl)

theorem derivative_1234_1 : e1234.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_1) (congrArg (Expr.smartMul e1233) derivative_115_1)).trans (by with_unfolding_all rfl)

theorem derivative_1235_1 : e1235.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_1 derivative_1234_1).trans (by with_unfolding_all rfl)

theorem derivative_1236_1 : e1236.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_1) (congrArg (Expr.smartMul e1235) derivative_229_1)).trans (by with_unfolding_all rfl)

theorem derivative_1237_1 : e1237.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_1) (congrArg (Expr.smartMul e1236) derivative_122_1)).trans (by with_unfolding_all rfl)

theorem derivative_1238_1 : e1238.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_1) (congrArg (Expr.smartMul e1230) derivative_97_1)).trans (by with_unfolding_all rfl)

theorem derivative_1239_1 : e1239.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_1) (congrArg (Expr.smartMul e1211) derivative_108_1)).trans (by with_unfolding_all rfl)

theorem derivative_1240_1 : e1240.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_1 derivative_1239_1).trans (by with_unfolding_all rfl)

theorem derivative_1241_1 : e1241.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_1) (congrArg (Expr.smartMul e1240) derivative_124_1)).trans (by with_unfolding_all rfl)

theorem derivative_1242_1 : e1242.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_1 derivative_1241_1).trans (by with_unfolding_all rfl)

theorem derivative_1243_1 : e1243.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_1) (congrArg (Expr.smartMul e1242) derivative_129_1)).trans (by with_unfolding_all rfl)

theorem derivative_1244_1 : e1244.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_1 derivative_1243_1).trans (by with_unfolding_all rfl)

theorem derivative_1245_1 : e1245.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_1) (congrArg (Expr.smartMul e1233) derivative_238_1)).trans (by with_unfolding_all rfl)

theorem derivative_1246_1 : e1246.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_1) (congrArg (Expr.smartMul e1245) derivative_119_1)).trans (by with_unfolding_all rfl)

theorem derivative_1247_1 : e1247.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_1) (congrArg (Expr.smartMul e1226) derivative_101_1)).trans (by with_unfolding_all rfl)

theorem derivative_1248_1 : e1248.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_1) (congrArg (Expr.smartMul e1230) derivative_86_1)).trans (by with_unfolding_all rfl)

theorem derivative_1249_1 : e1249.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_1).trans (by with_unfolding_all rfl)

theorem derivative_1250_1 : e1250.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_1 derivative_1249_1).trans (by with_unfolding_all rfl)

theorem derivative_1251_1 : e1251.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_1) (congrArg (Expr.smartMul e1250) derivative_120_1)).trans (by with_unfolding_all rfl)

theorem derivative_1252_1 : e1252.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_1 derivative_1251_1).trans (by with_unfolding_all rfl)

theorem derivative_1253_1 : e1253.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_1) (congrArg (Expr.smartMul e1252) derivative_73_1)).trans (by with_unfolding_all rfl)

theorem derivative_1254_1 : e1254.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_1 derivative_1253_1).trans (by with_unfolding_all rfl)

theorem derivative_1255_1 : e1255.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_1) (congrArg (Expr.smartMul e1252) derivative_121_1)).trans (by with_unfolding_all rfl)

theorem derivative_1256_1 : e1256.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_1 derivative_1255_1).trans (by with_unfolding_all rfl)

theorem derivative_1257_1 : e1257.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_1) (congrArg (Expr.smartMul e1256) derivative_248_1)).trans (by with_unfolding_all rfl)

theorem derivative_1258_1 : e1258.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_1) (congrArg (Expr.smartMul e1257) derivative_246_1)).trans (by with_unfolding_all rfl)

theorem derivative_1259_1 : e1259.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_1) (congrArg (Expr.smartMul e1258) derivative_121_1)).trans (by with_unfolding_all rfl)

theorem derivative_1260_1 : e1260.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_1) (congrArg (Expr.smartMul e1252) derivative_147_1)).trans (by with_unfolding_all rfl)

theorem derivative_1261_1 : e1261.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_1 derivative_1260_1).trans (by with_unfolding_all rfl)

theorem derivative_1262_1 : e1262.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_1) (congrArg (Expr.smartMul e1261) derivative_148_1)).trans (by with_unfolding_all rfl)

theorem derivative_1263_1 : e1263.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_1 derivative_1262_1).trans (by with_unfolding_all rfl)

theorem derivative_1264_1 : e1264.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_1).trans (by with_unfolding_all rfl)

theorem derivative_1265_1 : e1265.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_1) (congrArg (Expr.smartMul e1264) derivative_243_1)).trans (by with_unfolding_all rfl)

theorem derivative_1266_1 : e1266.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_1) (congrArg (Expr.smartMul e1265) derivative_241_1)).trans (by with_unfolding_all rfl)

theorem derivative_1267_1 : e1267.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_1) (congrArg (Expr.smartMul e1266) derivative_183_1)).trans (by with_unfolding_all rfl)

theorem derivative_1268_1 : e1268.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_1) (congrArg (Expr.smartMul e1261) derivative_67_1)).trans (by with_unfolding_all rfl)

theorem derivative_1269_1 : e1269.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_1) (congrArg (Expr.smartMul e1268) derivative_184_1)).trans (by with_unfolding_all rfl)

theorem derivative_1270_1 : e1270.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_1 derivative_1269_1).trans (by with_unfolding_all rfl)

theorem derivative_1271_1 : e1271.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_1 derivative_1270_1).trans (by with_unfolding_all rfl)

theorem derivative_1272_1 : e1272.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_1) (congrArg (Expr.smartMul e1271) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1273_1 : e1273.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_1) (congrArg (Expr.smartMul e1265) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1274_1 : e1274.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_1) (congrArg (Expr.smartMul e1261) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1275_1 : e1275.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_1).trans (by with_unfolding_all rfl)

theorem derivative_1276_1 : e1276.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_1 derivative_1275_1).trans (by with_unfolding_all rfl)

theorem derivative_1277_1 : e1277.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_1) (congrArg (Expr.smartMul e1276) derivative_168_1)).trans (by with_unfolding_all rfl)

theorem derivative_1278_1 : e1278.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_1) (congrArg (Expr.smartMul e1261) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1279_1 : e1279.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_1) (congrArg (Expr.smartMul e1265) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1280_1 : e1280.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_1 derivative_1279_1).trans (by with_unfolding_all rfl)

theorem derivative_1281_1 : e1281.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_1) (congrArg (Expr.smartMul e1280) derivative_161_1)).trans (by with_unfolding_all rfl)

theorem derivative_1282_1 : e1282.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_1 derivative_1281_1).trans (by with_unfolding_all rfl)

theorem derivative_1283_1 : e1283.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_1).trans (by with_unfolding_all rfl)

theorem derivative_1284_1 : e1284.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_1) (congrArg (Expr.smartMul e1283) derivative_257_1)).trans (by with_unfolding_all rfl)

theorem derivative_1285_1 : e1285.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_1) (congrArg (Expr.smartMul e1284) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1286_1 : e1286.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_1) (congrArg (Expr.smartMul e1280) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1287_1 : e1287.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_1 derivative_1286_1).trans (by with_unfolding_all rfl)

theorem derivative_1288_1 : e1288.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_1) (congrArg (Expr.smartMul e1287) derivative_172_1)).trans (by with_unfolding_all rfl)

theorem derivative_1289_1 : e1289.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_1 derivative_1288_1).trans (by with_unfolding_all rfl)

theorem derivative_1290_1 : e1290.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_1) (congrArg (Expr.smartMul e1289) derivative_251_1)).trans (by with_unfolding_all rfl)

theorem derivative_1291_1 : e1291.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_1) (congrArg (Expr.smartMul e1290) derivative_179_1)).trans (by with_unfolding_all rfl)

theorem derivative_1292_1 : e1292.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_1) (congrArg (Expr.smartMul e1284) derivative_154_1)).trans (by with_unfolding_all rfl)

theorem derivative_1293_1 : e1293.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_1) (congrArg (Expr.smartMul e1265) derivative_165_1)).trans (by with_unfolding_all rfl)

theorem derivative_1294_1 : e1294.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_1 derivative_1293_1).trans (by with_unfolding_all rfl)

theorem derivative_1295_1 : e1295.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_1) (congrArg (Expr.smartMul e1294) derivative_181_1)).trans (by with_unfolding_all rfl)

theorem derivative_1296_1 : e1296.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_1 derivative_1295_1).trans (by with_unfolding_all rfl)

theorem derivative_1297_1 : e1297.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_1) (congrArg (Expr.smartMul e1296) derivative_186_1)).trans (by with_unfolding_all rfl)

theorem derivative_1298_1 : e1298.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_1 derivative_1297_1).trans (by with_unfolding_all rfl)

theorem derivative_1299_1 : e1299.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_1) (congrArg (Expr.smartMul e1287) derivative_260_1)).trans (by with_unfolding_all rfl)

theorem derivative_1300_1 : e1300.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_1) (congrArg (Expr.smartMul e1299) derivative_176_1)).trans (by with_unfolding_all rfl)

theorem derivative_1301_1 : e1301.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_1) (congrArg (Expr.smartMul e1280) derivative_158_1)).trans (by with_unfolding_all rfl)

theorem derivative_1302_1 : e1302.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_1) (congrArg (Expr.smartMul e1284) derivative_143_1)).trans (by with_unfolding_all rfl)

theorem derivative_1303_1 : e1303.diff ⟨1, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_1).trans (by with_unfolding_all rfl)

theorem derivative_1304_1 : e1304.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_1 derivative_1303_1).trans (by with_unfolding_all rfl)

theorem derivative_1305_1 : e1305.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_1) (congrArg (Expr.smartMul e1304) derivative_177_1)).trans (by with_unfolding_all rfl)

theorem derivative_1306_1 : e1306.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_1 derivative_1305_1).trans (by with_unfolding_all rfl)

theorem derivative_1307_1 : e1307.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_1) (congrArg (Expr.smartMul e1306) derivative_188_1)).trans (by with_unfolding_all rfl)

theorem derivative_1308_1 : e1308.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1298_1 derivative_1307_1).trans (by with_unfolding_all rfl)

theorem derivative_194_2 : e194.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_2).trans (by with_unfolding_all rfl)

theorem derivative_1140_2 : e1140.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_2) (congrArg (Expr.smartMul e2) derivative_194_2)).trans (by with_unfolding_all rfl)

theorem derivative_191_2 : e191.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_2) (congrArg (Expr.smartMul e6) derivative_6_2)).trans (by with_unfolding_all rfl)

theorem derivative_192_2 : e192.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_2).trans (by with_unfolding_all rfl)

theorem derivative_193_2 : e193.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_2).trans (by with_unfolding_all rfl)

theorem derivative_1141_2 : e1141.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_2) (congrArg (Expr.smartMul e1140) derivative_193_2)).trans (by with_unfolding_all rfl)

theorem derivative_1142_2 : e1142.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_2) (congrArg (Expr.smartMul e1141) derivative_5_2)).trans (by with_unfolding_all rfl)

theorem derivative_1143_2 : e1143.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_2) (congrArg (Expr.smartMul e2) derivative_6_2)).trans (by with_unfolding_all rfl)

theorem derivative_1144_2 : e1144.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_2) (congrArg (Expr.smartMul e1143) derivative_7_2)).trans (by with_unfolding_all rfl)

theorem derivative_1145_2 : e1145.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_2 derivative_1144_2).trans (by with_unfolding_all rfl)

theorem derivative_1146_2 : e1146.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_2) (congrArg (Expr.smartMul e1145) derivative_10_2)).trans (by with_unfolding_all rfl)

theorem derivative_1147_2 : e1147.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_2) (congrArg (Expr.smartMul e1145) derivative_8_2)).trans (by with_unfolding_all rfl)

theorem derivative_1148_2 : e1148.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_2 derivative_1147_2).trans (by with_unfolding_all rfl)

theorem derivative_203_2 : e203.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_2) (congrArg (Expr.smartMul e30) derivative_13_2)).trans (by with_unfolding_all rfl)

theorem derivative_204_2 : e204.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_2).trans (by with_unfolding_all rfl)

theorem derivative_1149_2 : e1149.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_2) (congrArg (Expr.smartMul e1148) derivative_204_2)).trans (by with_unfolding_all rfl)

theorem derivative_200_2 : e200.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_2) (congrArg (Expr.smartMul e30) derivative_30_2)).trans (by with_unfolding_all rfl)

theorem derivative_201_2 : e201.diff ⟨2, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_2).trans (by with_unfolding_all rfl)

theorem derivative_202_2 : e202.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_2).trans (by with_unfolding_all rfl)

theorem derivative_1150_2 : e1150.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_2) (congrArg (Expr.smartMul e1149) derivative_202_2)).trans (by with_unfolding_all rfl)

theorem derivative_1151_2 : e1151.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_2) (congrArg (Expr.smartMul e1150) derivative_8_2)).trans (by with_unfolding_all rfl)

theorem derivative_1152_2 : e1152.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_2) (congrArg (Expr.smartMul e1145) derivative_31_2)).trans (by with_unfolding_all rfl)

theorem derivative_1153_2 : e1153.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_2 derivative_1152_2).trans (by with_unfolding_all rfl)

theorem derivative_1154_2 : e1154.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_2) (congrArg (Expr.smartMul e1153) derivative_32_2)).trans (by with_unfolding_all rfl)

theorem derivative_1155_2 : e1155.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_2 derivative_1154_2).trans (by with_unfolding_all rfl)

theorem derivative_1156_2 : e1156.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_2).trans (by with_unfolding_all rfl)

theorem derivative_1157_2 : e1157.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_2) (congrArg (Expr.smartMul e1156) derivative_199_2)).trans (by with_unfolding_all rfl)

theorem derivative_1158_2 : e1158.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_2) (congrArg (Expr.smartMul e1157) derivative_197_2)).trans (by with_unfolding_all rfl)

theorem derivative_1159_2 : e1159.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_2) (congrArg (Expr.smartMul e1158) derivative_68_2)).trans (by with_unfolding_all rfl)

theorem derivative_1160_2 : e1160.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_2) (congrArg (Expr.smartMul e1153) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1161_2 : e1161.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_2) (congrArg (Expr.smartMul e1160) derivative_69_2)).trans (by with_unfolding_all rfl)

theorem derivative_1162_2 : e1162.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_2 derivative_1161_2).trans (by with_unfolding_all rfl)

theorem derivative_1163_2 : e1163.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_2 derivative_1162_2).trans (by with_unfolding_all rfl)

theorem derivative_1164_2 : e1164.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_2) (congrArg (Expr.smartMul e1163) derivative_66_2)).trans (by with_unfolding_all rfl)

theorem derivative_1165_2 : e1165.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_2) (congrArg (Expr.smartMul e1157) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1166_2 : e1166.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_2) (congrArg (Expr.smartMul e1153) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1167_2 : e1167.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_2).trans (by with_unfolding_all rfl)

theorem derivative_1168_2 : e1168.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_2 derivative_1167_2).trans (by with_unfolding_all rfl)

theorem derivative_1169_2 : e1169.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_2) (congrArg (Expr.smartMul e1168) derivative_52_2)).trans (by with_unfolding_all rfl)

theorem derivative_1170_2 : e1170.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_2) (congrArg (Expr.smartMul e1153) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1171_2 : e1171.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_2) (congrArg (Expr.smartMul e1157) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1172_2 : e1172.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_2 derivative_1171_2).trans (by with_unfolding_all rfl)

theorem derivative_1173_2 : e1173.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_2) (congrArg (Expr.smartMul e1172) derivative_45_2)).trans (by with_unfolding_all rfl)

theorem derivative_1174_2 : e1174.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_2 derivative_1173_2).trans (by with_unfolding_all rfl)

theorem derivative_1175_2 : e1175.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_2).trans (by with_unfolding_all rfl)

theorem derivative_1176_2 : e1176.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_2) (congrArg (Expr.smartMul e1175) derivative_213_2)).trans (by with_unfolding_all rfl)

theorem derivative_1177_2 : e1177.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_2) (congrArg (Expr.smartMul e1176) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1178_2 : e1178.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_2) (congrArg (Expr.smartMul e1172) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1179_2 : e1179.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_2 derivative_1178_2).trans (by with_unfolding_all rfl)

theorem derivative_1180_2 : e1180.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_2) (congrArg (Expr.smartMul e1179) derivative_56_2)).trans (by with_unfolding_all rfl)

theorem derivative_1181_2 : e1181.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_2 derivative_1180_2).trans (by with_unfolding_all rfl)

theorem derivative_1182_2 : e1182.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_2) (congrArg (Expr.smartMul e1181) derivative_207_2)).trans (by with_unfolding_all rfl)

theorem derivative_1183_2 : e1183.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_2) (congrArg (Expr.smartMul e1182) derivative_63_2)).trans (by with_unfolding_all rfl)

theorem derivative_1184_2 : e1184.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_2) (congrArg (Expr.smartMul e1176) derivative_38_2)).trans (by with_unfolding_all rfl)

theorem derivative_1185_2 : e1185.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_2) (congrArg (Expr.smartMul e1157) derivative_49_2)).trans (by with_unfolding_all rfl)

theorem derivative_1186_2 : e1186.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_2 derivative_1185_2).trans (by with_unfolding_all rfl)

theorem derivative_1187_2 : e1187.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_2) (congrArg (Expr.smartMul e1186) derivative_65_2)).trans (by with_unfolding_all rfl)

theorem derivative_1188_2 : e1188.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_2 derivative_1187_2).trans (by with_unfolding_all rfl)

theorem derivative_1189_2 : e1189.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_2) (congrArg (Expr.smartMul e1188) derivative_71_2)).trans (by with_unfolding_all rfl)

theorem derivative_1190_2 : e1190.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_2 derivative_1189_2).trans (by with_unfolding_all rfl)

theorem derivative_1191_2 : e1191.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_2) (congrArg (Expr.smartMul e1179) derivative_216_2)).trans (by with_unfolding_all rfl)

theorem derivative_1192_2 : e1192.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_2) (congrArg (Expr.smartMul e1191) derivative_60_2)).trans (by with_unfolding_all rfl)

theorem derivative_1193_2 : e1193.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_2) (congrArg (Expr.smartMul e1172) derivative_42_2)).trans (by with_unfolding_all rfl)

theorem derivative_1194_2 : e1194.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_2) (congrArg (Expr.smartMul e1176) derivative_26_2)).trans (by with_unfolding_all rfl)

theorem derivative_1195_2 : e1195.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_2).trans (by with_unfolding_all rfl)

theorem derivative_1196_2 : e1196.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_2 derivative_1195_2).trans (by with_unfolding_all rfl)

theorem derivative_1197_2 : e1197.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_2) (congrArg (Expr.smartMul e1196) derivative_61_2)).trans (by with_unfolding_all rfl)

theorem derivative_1198_2 : e1198.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_2 derivative_1197_2).trans (by with_unfolding_all rfl)

theorem derivative_1199_2 : e1199.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_2) (congrArg (Expr.smartMul e1198) derivative_73_2)).trans (by with_unfolding_all rfl)

theorem derivative_1200_2 : e1200.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_2 derivative_1199_2).trans (by with_unfolding_all rfl)

theorem derivative_1201_2 : e1201.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_2) (congrArg (Expr.smartMul e1198) derivative_62_2)).trans (by with_unfolding_all rfl)

theorem derivative_1202_2 : e1202.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_2 derivative_1201_2).trans (by with_unfolding_all rfl)

theorem derivative_1203_2 : e1203.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_2) (congrArg (Expr.smartMul e1202) derivative_226_2)).trans (by with_unfolding_all rfl)

theorem derivative_1204_2 : e1204.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_2) (congrArg (Expr.smartMul e1203) derivative_224_2)).trans (by with_unfolding_all rfl)

theorem derivative_1205_2 : e1205.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_2) (congrArg (Expr.smartMul e1204) derivative_62_2)).trans (by with_unfolding_all rfl)

theorem derivative_1206_2 : e1206.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_2) (congrArg (Expr.smartMul e1198) derivative_90_2)).trans (by with_unfolding_all rfl)

theorem derivative_1207_2 : e1207.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_2 derivative_1206_2).trans (by with_unfolding_all rfl)

theorem derivative_1208_2 : e1208.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_2) (congrArg (Expr.smartMul e1207) derivative_91_2)).trans (by with_unfolding_all rfl)

theorem derivative_1209_2 : e1209.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_2 derivative_1208_2).trans (by with_unfolding_all rfl)

theorem derivative_1210_2 : e1210.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_2).trans (by with_unfolding_all rfl)

theorem derivative_1211_2 : e1211.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_2) (congrArg (Expr.smartMul e1210) derivative_221_2)).trans (by with_unfolding_all rfl)

theorem derivative_1212_2 : e1212.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_2) (congrArg (Expr.smartMul e1211) derivative_219_2)).trans (by with_unfolding_all rfl)

theorem derivative_1213_2 : e1213.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_2) (congrArg (Expr.smartMul e1212) derivative_126_2)).trans (by with_unfolding_all rfl)

theorem derivative_1214_2 : e1214.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_2) (congrArg (Expr.smartMul e1207) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1215_2 : e1215.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_2) (congrArg (Expr.smartMul e1214) derivative_127_2)).trans (by with_unfolding_all rfl)

theorem derivative_1216_2 : e1216.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_2 derivative_1215_2).trans (by with_unfolding_all rfl)

theorem derivative_1217_2 : e1217.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_2 derivative_1216_2).trans (by with_unfolding_all rfl)

theorem derivative_1218_2 : e1218.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_2) (congrArg (Expr.smartMul e1217) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1219_2 : e1219.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_2) (congrArg (Expr.smartMul e1211) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1220_2 : e1220.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_2) (congrArg (Expr.smartMul e1207) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1221_2 : e1221.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_2).trans (by with_unfolding_all rfl)

theorem derivative_1222_2 : e1222.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_2 derivative_1221_2).trans (by with_unfolding_all rfl)

theorem derivative_1223_2 : e1223.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_2) (congrArg (Expr.smartMul e1222) derivative_111_2)).trans (by with_unfolding_all rfl)

theorem derivative_1224_2 : e1224.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_2) (congrArg (Expr.smartMul e1207) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1225_2 : e1225.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_2) (congrArg (Expr.smartMul e1211) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1226_2 : e1226.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_2 derivative_1225_2).trans (by with_unfolding_all rfl)

theorem derivative_1227_2 : e1227.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_2) (congrArg (Expr.smartMul e1226) derivative_104_2)).trans (by with_unfolding_all rfl)

theorem derivative_1228_2 : e1228.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_2 derivative_1227_2).trans (by with_unfolding_all rfl)

theorem derivative_1229_2 : e1229.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_2).trans (by with_unfolding_all rfl)

theorem derivative_1230_2 : e1230.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_2) (congrArg (Expr.smartMul e1229) derivative_235_2)).trans (by with_unfolding_all rfl)

theorem derivative_1231_2 : e1231.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_2) (congrArg (Expr.smartMul e1230) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1232_2 : e1232.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_2) (congrArg (Expr.smartMul e1226) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1233_2 : e1233.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_2 derivative_1232_2).trans (by with_unfolding_all rfl)

theorem derivative_1234_2 : e1234.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_2) (congrArg (Expr.smartMul e1233) derivative_115_2)).trans (by with_unfolding_all rfl)

theorem derivative_1235_2 : e1235.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_2 derivative_1234_2).trans (by with_unfolding_all rfl)

theorem derivative_1236_2 : e1236.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_2) (congrArg (Expr.smartMul e1235) derivative_229_2)).trans (by with_unfolding_all rfl)

theorem derivative_1237_2 : e1237.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_2) (congrArg (Expr.smartMul e1236) derivative_122_2)).trans (by with_unfolding_all rfl)

theorem derivative_1238_2 : e1238.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_2) (congrArg (Expr.smartMul e1230) derivative_97_2)).trans (by with_unfolding_all rfl)

theorem derivative_1239_2 : e1239.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_2) (congrArg (Expr.smartMul e1211) derivative_108_2)).trans (by with_unfolding_all rfl)

theorem derivative_1240_2 : e1240.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_2 derivative_1239_2).trans (by with_unfolding_all rfl)

theorem derivative_1241_2 : e1241.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_2) (congrArg (Expr.smartMul e1240) derivative_124_2)).trans (by with_unfolding_all rfl)

theorem derivative_1242_2 : e1242.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_2 derivative_1241_2).trans (by with_unfolding_all rfl)

theorem derivative_1243_2 : e1243.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_2) (congrArg (Expr.smartMul e1242) derivative_129_2)).trans (by with_unfolding_all rfl)

theorem derivative_1244_2 : e1244.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_2 derivative_1243_2).trans (by with_unfolding_all rfl)

theorem derivative_1245_2 : e1245.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_2) (congrArg (Expr.smartMul e1233) derivative_238_2)).trans (by with_unfolding_all rfl)

theorem derivative_1246_2 : e1246.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_2) (congrArg (Expr.smartMul e1245) derivative_119_2)).trans (by with_unfolding_all rfl)

theorem derivative_1247_2 : e1247.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_2) (congrArg (Expr.smartMul e1226) derivative_101_2)).trans (by with_unfolding_all rfl)

theorem derivative_1248_2 : e1248.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_2) (congrArg (Expr.smartMul e1230) derivative_86_2)).trans (by with_unfolding_all rfl)

theorem derivative_1249_2 : e1249.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_2).trans (by with_unfolding_all rfl)

theorem derivative_1250_2 : e1250.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_2 derivative_1249_2).trans (by with_unfolding_all rfl)

theorem derivative_1251_2 : e1251.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_2) (congrArg (Expr.smartMul e1250) derivative_120_2)).trans (by with_unfolding_all rfl)

theorem derivative_1252_2 : e1252.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_2 derivative_1251_2).trans (by with_unfolding_all rfl)

theorem derivative_1253_2 : e1253.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_2) (congrArg (Expr.smartMul e1252) derivative_73_2)).trans (by with_unfolding_all rfl)

theorem derivative_1254_2 : e1254.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_2 derivative_1253_2).trans (by with_unfolding_all rfl)

theorem derivative_1255_2 : e1255.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_2) (congrArg (Expr.smartMul e1252) derivative_121_2)).trans (by with_unfolding_all rfl)

theorem derivative_1256_2 : e1256.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_2 derivative_1255_2).trans (by with_unfolding_all rfl)

theorem derivative_1257_2 : e1257.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_2) (congrArg (Expr.smartMul e1256) derivative_248_2)).trans (by with_unfolding_all rfl)

theorem derivative_1258_2 : e1258.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_2) (congrArg (Expr.smartMul e1257) derivative_246_2)).trans (by with_unfolding_all rfl)

theorem derivative_1259_2 : e1259.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_2) (congrArg (Expr.smartMul e1258) derivative_121_2)).trans (by with_unfolding_all rfl)

theorem derivative_1260_2 : e1260.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_2) (congrArg (Expr.smartMul e1252) derivative_147_2)).trans (by with_unfolding_all rfl)

theorem derivative_1261_2 : e1261.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_2 derivative_1260_2).trans (by with_unfolding_all rfl)

theorem derivative_1262_2 : e1262.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_2) (congrArg (Expr.smartMul e1261) derivative_148_2)).trans (by with_unfolding_all rfl)

theorem derivative_1263_2 : e1263.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_2 derivative_1262_2).trans (by with_unfolding_all rfl)

theorem derivative_1264_2 : e1264.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_2).trans (by with_unfolding_all rfl)

theorem derivative_1265_2 : e1265.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_2) (congrArg (Expr.smartMul e1264) derivative_243_2)).trans (by with_unfolding_all rfl)

theorem derivative_1266_2 : e1266.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_2) (congrArg (Expr.smartMul e1265) derivative_241_2)).trans (by with_unfolding_all rfl)

theorem derivative_1267_2 : e1267.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_2) (congrArg (Expr.smartMul e1266) derivative_183_2)).trans (by with_unfolding_all rfl)

theorem derivative_1268_2 : e1268.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_2) (congrArg (Expr.smartMul e1261) derivative_67_2)).trans (by with_unfolding_all rfl)

theorem derivative_1269_2 : e1269.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_2) (congrArg (Expr.smartMul e1268) derivative_184_2)).trans (by with_unfolding_all rfl)

theorem derivative_1270_2 : e1270.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_2 derivative_1269_2).trans (by with_unfolding_all rfl)

theorem derivative_1271_2 : e1271.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_2 derivative_1270_2).trans (by with_unfolding_all rfl)

theorem derivative_1272_2 : e1272.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_2) (congrArg (Expr.smartMul e1271) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1273_2 : e1273.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_2) (congrArg (Expr.smartMul e1265) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1274_2 : e1274.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_2) (congrArg (Expr.smartMul e1261) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1275_2 : e1275.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_2).trans (by with_unfolding_all rfl)

theorem derivative_1276_2 : e1276.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_2 derivative_1275_2).trans (by with_unfolding_all rfl)

theorem derivative_1277_2 : e1277.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_2) (congrArg (Expr.smartMul e1276) derivative_168_2)).trans (by with_unfolding_all rfl)

theorem derivative_1278_2 : e1278.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_2) (congrArg (Expr.smartMul e1261) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1279_2 : e1279.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_2) (congrArg (Expr.smartMul e1265) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1280_2 : e1280.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_2 derivative_1279_2).trans (by with_unfolding_all rfl)

theorem derivative_1281_2 : e1281.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_2) (congrArg (Expr.smartMul e1280) derivative_161_2)).trans (by with_unfolding_all rfl)

theorem derivative_1282_2 : e1282.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_2 derivative_1281_2).trans (by with_unfolding_all rfl)

theorem derivative_1283_2 : e1283.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_2).trans (by with_unfolding_all rfl)

theorem derivative_1284_2 : e1284.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_2) (congrArg (Expr.smartMul e1283) derivative_257_2)).trans (by with_unfolding_all rfl)

theorem derivative_1285_2 : e1285.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_2) (congrArg (Expr.smartMul e1284) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1286_2 : e1286.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_2) (congrArg (Expr.smartMul e1280) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1287_2 : e1287.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_2 derivative_1286_2).trans (by with_unfolding_all rfl)

theorem derivative_1288_2 : e1288.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_2) (congrArg (Expr.smartMul e1287) derivative_172_2)).trans (by with_unfolding_all rfl)

theorem derivative_1289_2 : e1289.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_2 derivative_1288_2).trans (by with_unfolding_all rfl)

theorem derivative_1290_2 : e1290.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_2) (congrArg (Expr.smartMul e1289) derivative_251_2)).trans (by with_unfolding_all rfl)

theorem derivative_1291_2 : e1291.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_2) (congrArg (Expr.smartMul e1290) derivative_179_2)).trans (by with_unfolding_all rfl)

theorem derivative_1292_2 : e1292.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_2) (congrArg (Expr.smartMul e1284) derivative_154_2)).trans (by with_unfolding_all rfl)

theorem derivative_1293_2 : e1293.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_2) (congrArg (Expr.smartMul e1265) derivative_165_2)).trans (by with_unfolding_all rfl)

theorem derivative_1294_2 : e1294.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_2 derivative_1293_2).trans (by with_unfolding_all rfl)

theorem derivative_1295_2 : e1295.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_2) (congrArg (Expr.smartMul e1294) derivative_181_2)).trans (by with_unfolding_all rfl)

theorem derivative_1296_2 : e1296.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_2 derivative_1295_2).trans (by with_unfolding_all rfl)

theorem derivative_1297_2 : e1297.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_2) (congrArg (Expr.smartMul e1296) derivative_186_2)).trans (by with_unfolding_all rfl)

theorem derivative_1298_2 : e1298.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_2 derivative_1297_2).trans (by with_unfolding_all rfl)

theorem derivative_1299_2 : e1299.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_2) (congrArg (Expr.smartMul e1287) derivative_260_2)).trans (by with_unfolding_all rfl)

theorem derivative_1300_2 : e1300.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_2) (congrArg (Expr.smartMul e1299) derivative_176_2)).trans (by with_unfolding_all rfl)

theorem derivative_1301_2 : e1301.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_2) (congrArg (Expr.smartMul e1280) derivative_158_2)).trans (by with_unfolding_all rfl)

theorem derivative_1302_2 : e1302.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_2) (congrArg (Expr.smartMul e1284) derivative_143_2)).trans (by with_unfolding_all rfl)

theorem derivative_1303_2 : e1303.diff ⟨2, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_2).trans (by with_unfolding_all rfl)

theorem derivative_1304_2 : e1304.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_2 derivative_1303_2).trans (by with_unfolding_all rfl)

theorem derivative_1305_2 : e1305.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_2) (congrArg (Expr.smartMul e1304) derivative_177_2)).trans (by with_unfolding_all rfl)

theorem derivative_1306_2 : e1306.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_2 derivative_1305_2).trans (by with_unfolding_all rfl)

theorem derivative_1307_2 : e1307.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_2) (congrArg (Expr.smartMul e1306) derivative_188_2)).trans (by with_unfolding_all rfl)

theorem derivative_1308_2 : e1308.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1298_2 derivative_1307_2).trans (by with_unfolding_all rfl)

theorem derivative_194_3 : e194.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_3).trans (by with_unfolding_all rfl)

theorem derivative_1140_3 : e1140.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_3) (congrArg (Expr.smartMul e2) derivative_194_3)).trans (by with_unfolding_all rfl)

theorem derivative_191_3 : e191.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_3) (congrArg (Expr.smartMul e6) derivative_6_3)).trans (by with_unfolding_all rfl)

theorem derivative_192_3 : e192.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_3).trans (by with_unfolding_all rfl)

theorem derivative_193_3 : e193.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_3).trans (by with_unfolding_all rfl)

theorem derivative_1141_3 : e1141.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_3) (congrArg (Expr.smartMul e1140) derivative_193_3)).trans (by with_unfolding_all rfl)

theorem derivative_1142_3 : e1142.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_3) (congrArg (Expr.smartMul e1141) derivative_5_3)).trans (by with_unfolding_all rfl)

theorem derivative_1143_3 : e1143.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_3) (congrArg (Expr.smartMul e2) derivative_6_3)).trans (by with_unfolding_all rfl)

theorem derivative_1144_3 : e1144.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_3) (congrArg (Expr.smartMul e1143) derivative_7_3)).trans (by with_unfolding_all rfl)

theorem derivative_1145_3 : e1145.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_3 derivative_1144_3).trans (by with_unfolding_all rfl)

theorem derivative_1146_3 : e1146.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_3) (congrArg (Expr.smartMul e1145) derivative_10_3)).trans (by with_unfolding_all rfl)

theorem derivative_1147_3 : e1147.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_3) (congrArg (Expr.smartMul e1145) derivative_8_3)).trans (by with_unfolding_all rfl)

theorem derivative_1148_3 : e1148.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_3 derivative_1147_3).trans (by with_unfolding_all rfl)

theorem derivative_203_3 : e203.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_3) (congrArg (Expr.smartMul e30) derivative_13_3)).trans (by with_unfolding_all rfl)

theorem derivative_204_3 : e204.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_3).trans (by with_unfolding_all rfl)

theorem derivative_1149_3 : e1149.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_3) (congrArg (Expr.smartMul e1148) derivative_204_3)).trans (by with_unfolding_all rfl)

theorem derivative_200_3 : e200.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_3) (congrArg (Expr.smartMul e30) derivative_30_3)).trans (by with_unfolding_all rfl)

theorem derivative_201_3 : e201.diff ⟨3, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_3).trans (by with_unfolding_all rfl)

theorem derivative_202_3 : e202.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_3).trans (by with_unfolding_all rfl)

theorem derivative_1150_3 : e1150.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_3) (congrArg (Expr.smartMul e1149) derivative_202_3)).trans (by with_unfolding_all rfl)

theorem derivative_1151_3 : e1151.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_3) (congrArg (Expr.smartMul e1150) derivative_8_3)).trans (by with_unfolding_all rfl)

theorem derivative_1152_3 : e1152.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_3) (congrArg (Expr.smartMul e1145) derivative_31_3)).trans (by with_unfolding_all rfl)

theorem derivative_1153_3 : e1153.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_3 derivative_1152_3).trans (by with_unfolding_all rfl)

theorem derivative_1154_3 : e1154.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_3) (congrArg (Expr.smartMul e1153) derivative_32_3)).trans (by with_unfolding_all rfl)

theorem derivative_1155_3 : e1155.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_3 derivative_1154_3).trans (by with_unfolding_all rfl)

theorem derivative_1156_3 : e1156.diff ⟨3, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_3).trans (by with_unfolding_all rfl)

theorem derivative_1157_3 : e1157.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_3) (congrArg (Expr.smartMul e1156) derivative_199_3)).trans (by with_unfolding_all rfl)

theorem derivative_1158_3 : e1158.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_3) (congrArg (Expr.smartMul e1157) derivative_197_3)).trans (by with_unfolding_all rfl)

theorem derivative_1159_3 : e1159.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_3) (congrArg (Expr.smartMul e1158) derivative_68_3)).trans (by with_unfolding_all rfl)

theorem derivative_1160_3 : e1160.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_3) (congrArg (Expr.smartMul e1153) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1161_3 : e1161.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_3) (congrArg (Expr.smartMul e1160) derivative_69_3)).trans (by with_unfolding_all rfl)

theorem derivative_1162_3 : e1162.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_3 derivative_1161_3).trans (by with_unfolding_all rfl)

theorem derivative_1163_3 : e1163.diff ⟨3, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_3 derivative_1162_3).trans (by with_unfolding_all rfl)

theorem derivative_1164_3 : e1164.diff ⟨3, by decide⟩ = e13496 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_3) (congrArg (Expr.smartMul e1163) derivative_66_3)).trans (by with_unfolding_all rfl)

theorem derivative_1165_3 : e1165.diff ⟨3, by decide⟩ = e13497 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_3) (congrArg (Expr.smartMul e1157) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1166_3 : e1166.diff ⟨3, by decide⟩ = e13498 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_3) (congrArg (Expr.smartMul e1153) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1167_3 : e1167.diff ⟨3, by decide⟩ = e13499 := (congrArg Expr.smartNeg derivative_1166_3).trans (by with_unfolding_all rfl)

theorem derivative_1168_3 : e1168.diff ⟨3, by decide⟩ = e13500 := (congrArg₂ Expr.smartAdd derivative_1165_3 derivative_1167_3).trans (by with_unfolding_all rfl)

theorem derivative_1169_3 : e1169.diff ⟨3, by decide⟩ = e13503 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_3) (congrArg (Expr.smartMul e1168) derivative_52_3)).trans (by with_unfolding_all rfl)

theorem derivative_1170_3 : e1170.diff ⟨3, by decide⟩ = e13504 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_3) (congrArg (Expr.smartMul e1153) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1171_3 : e1171.diff ⟨3, by decide⟩ = e13505 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_3) (congrArg (Expr.smartMul e1157) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1172_3 : e1172.diff ⟨3, by decide⟩ = e13506 := (congrArg₂ Expr.smartAdd derivative_1170_3 derivative_1171_3).trans (by with_unfolding_all rfl)

theorem derivative_1173_3 : e1173.diff ⟨3, by decide⟩ = e13509 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_3) (congrArg (Expr.smartMul e1172) derivative_45_3)).trans (by with_unfolding_all rfl)

theorem derivative_1174_3 : e1174.diff ⟨3, by decide⟩ = e13510 := (congrArg₂ Expr.smartAdd derivative_1173_3 derivative_1173_3).trans (by with_unfolding_all rfl)

theorem derivative_1175_3 : e1175.diff ⟨3, by decide⟩ = e13511 := (congrArg Expr.smartNeg derivative_1174_3).trans (by with_unfolding_all rfl)

theorem derivative_1176_3 : e1176.diff ⟨3, by decide⟩ = e13514 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_3) (congrArg (Expr.smartMul e1175) derivative_213_3)).trans (by with_unfolding_all rfl)

theorem derivative_1177_3 : e1177.diff ⟨3, by decide⟩ = e13517 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_3) (congrArg (Expr.smartMul e1176) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1178_3 : e1178.diff ⟨3, by decide⟩ = e13520 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_3) (congrArg (Expr.smartMul e1172) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1179_3 : e1179.diff ⟨3, by decide⟩ = e13521 := (congrArg₂ Expr.smartAdd derivative_1177_3 derivative_1178_3).trans (by with_unfolding_all rfl)

theorem derivative_1180_3 : e1180.diff ⟨3, by decide⟩ = e13524 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_3) (congrArg (Expr.smartMul e1179) derivative_56_3)).trans (by with_unfolding_all rfl)

theorem derivative_1181_3 : e1181.diff ⟨3, by decide⟩ = e13525 := (congrArg₂ Expr.smartAdd derivative_1169_3 derivative_1180_3).trans (by with_unfolding_all rfl)

theorem derivative_1182_3 : e1182.diff ⟨3, by decide⟩ = e13528 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_3) (congrArg (Expr.smartMul e1181) derivative_207_3)).trans (by with_unfolding_all rfl)

theorem derivative_1183_3 : e1183.diff ⟨3, by decide⟩ = e13531 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_3) (congrArg (Expr.smartMul e1182) derivative_63_3)).trans (by with_unfolding_all rfl)

theorem derivative_1184_3 : e1184.diff ⟨3, by decide⟩ = e13532 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_3) (congrArg (Expr.smartMul e1176) derivative_38_3)).trans (by with_unfolding_all rfl)

theorem derivative_1185_3 : e1185.diff ⟨3, by decide⟩ = e13533 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_3) (congrArg (Expr.smartMul e1157) derivative_49_3)).trans (by with_unfolding_all rfl)

theorem derivative_1186_3 : e1186.diff ⟨3, by decide⟩ = e13534 := (congrArg₂ Expr.smartAdd derivative_1184_3 derivative_1185_3).trans (by with_unfolding_all rfl)

theorem derivative_1187_3 : e1187.diff ⟨3, by decide⟩ = e13537 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_3) (congrArg (Expr.smartMul e1186) derivative_65_3)).trans (by with_unfolding_all rfl)

theorem derivative_1188_3 : e1188.diff ⟨3, by decide⟩ = e13538 := (congrArg₂ Expr.smartAdd derivative_1183_3 derivative_1187_3).trans (by with_unfolding_all rfl)

theorem derivative_1189_3 : e1189.diff ⟨3, by decide⟩ = e13539 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_3) (congrArg (Expr.smartMul e1188) derivative_71_3)).trans (by with_unfolding_all rfl)

theorem derivative_1190_3 : e1190.diff ⟨3, by decide⟩ = e13540 := (congrArg₂ Expr.smartAdd derivative_1164_3 derivative_1189_3).trans (by with_unfolding_all rfl)

theorem derivative_1191_3 : e1191.diff ⟨3, by decide⟩ = e13543 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_3) (congrArg (Expr.smartMul e1179) derivative_216_3)).trans (by with_unfolding_all rfl)

theorem derivative_1192_3 : e1192.diff ⟨3, by decide⟩ = e13546 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_3) (congrArg (Expr.smartMul e1191) derivative_60_3)).trans (by with_unfolding_all rfl)

theorem derivative_1193_3 : e1193.diff ⟨3, by decide⟩ = e13549 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_3) (congrArg (Expr.smartMul e1172) derivative_42_3)).trans (by with_unfolding_all rfl)

theorem derivative_1194_3 : e1194.diff ⟨3, by decide⟩ = e13552 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_3) (congrArg (Expr.smartMul e1176) derivative_26_3)).trans (by with_unfolding_all rfl)

theorem derivative_1195_3 : e1195.diff ⟨3, by decide⟩ = e13553 := (congrArg Expr.smartNeg derivative_1194_3).trans (by with_unfolding_all rfl)

theorem derivative_1196_3 : e1196.diff ⟨3, by decide⟩ = e13554 := (congrArg₂ Expr.smartAdd derivative_1193_3 derivative_1195_3).trans (by with_unfolding_all rfl)

theorem derivative_1197_3 : e1197.diff ⟨3, by decide⟩ = e13557 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_3) (congrArg (Expr.smartMul e1196) derivative_61_3)).trans (by with_unfolding_all rfl)

theorem derivative_1198_3 : e1198.diff ⟨3, by decide⟩ = e13558 := (congrArg₂ Expr.smartAdd derivative_1192_3 derivative_1197_3).trans (by with_unfolding_all rfl)

theorem derivative_1199_3 : e1199.diff ⟨3, by decide⟩ = e13559 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_3) (congrArg (Expr.smartMul e1198) derivative_73_3)).trans (by with_unfolding_all rfl)

theorem derivative_1200_3 : e1200.diff ⟨3, by decide⟩ = e13560 := (congrArg₂ Expr.smartAdd derivative_1190_3 derivative_1199_3).trans (by with_unfolding_all rfl)

theorem derivative_1201_3 : e1201.diff ⟨3, by decide⟩ = e13563 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_3) (congrArg (Expr.smartMul e1198) derivative_62_3)).trans (by with_unfolding_all rfl)

theorem derivative_1202_3 : e1202.diff ⟨3, by decide⟩ = e13564 := (congrArg₂ Expr.smartAdd derivative_1201_3 derivative_1201_3).trans (by with_unfolding_all rfl)

theorem derivative_1203_3 : e1203.diff ⟨3, by decide⟩ = e13567 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_3) (congrArg (Expr.smartMul e1202) derivative_226_3)).trans (by with_unfolding_all rfl)

theorem derivative_1204_3 : e1204.diff ⟨3, by decide⟩ = e13570 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_3) (congrArg (Expr.smartMul e1203) derivative_224_3)).trans (by with_unfolding_all rfl)

theorem derivative_1205_3 : e1205.diff ⟨3, by decide⟩ = e13573 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_3) (congrArg (Expr.smartMul e1204) derivative_62_3)).trans (by with_unfolding_all rfl)

theorem derivative_1206_3 : e1206.diff ⟨3, by decide⟩ = e13576 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_3) (congrArg (Expr.smartMul e1198) derivative_90_3)).trans (by with_unfolding_all rfl)

theorem derivative_1207_3 : e1207.diff ⟨3, by decide⟩ = e13577 := (congrArg₂ Expr.smartAdd derivative_1205_3 derivative_1206_3).trans (by with_unfolding_all rfl)

theorem derivative_1208_3 : e1208.diff ⟨3, by decide⟩ = e13580 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_3) (congrArg (Expr.smartMul e1207) derivative_91_3)).trans (by with_unfolding_all rfl)

theorem derivative_1209_3 : e1209.diff ⟨3, by decide⟩ = e13581 := (congrArg₂ Expr.smartAdd derivative_1208_3 derivative_1208_3).trans (by with_unfolding_all rfl)

theorem derivative_1210_3 : e1210.diff ⟨3, by decide⟩ = e13582 := (congrArg Expr.smartNeg derivative_1209_3).trans (by with_unfolding_all rfl)

theorem derivative_1211_3 : e1211.diff ⟨3, by decide⟩ = e13585 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_3) (congrArg (Expr.smartMul e1210) derivative_221_3)).trans (by with_unfolding_all rfl)

theorem derivative_1212_3 : e1212.diff ⟨3, by decide⟩ = e13588 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_3) (congrArg (Expr.smartMul e1211) derivative_219_3)).trans (by with_unfolding_all rfl)

theorem derivative_1213_3 : e1213.diff ⟨3, by decide⟩ = e13591 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_3) (congrArg (Expr.smartMul e1212) derivative_126_3)).trans (by with_unfolding_all rfl)

theorem derivative_1214_3 : e1214.diff ⟨3, by decide⟩ = e13592 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_3) (congrArg (Expr.smartMul e1207) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1215_3 : e1215.diff ⟨3, by decide⟩ = e13595 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_3) (congrArg (Expr.smartMul e1214) derivative_127_3)).trans (by with_unfolding_all rfl)

theorem derivative_1216_3 : e1216.diff ⟨3, by decide⟩ = e13596 := (congrArg₂ Expr.smartAdd derivative_1213_3 derivative_1215_3).trans (by with_unfolding_all rfl)

theorem derivative_1217_3 : e1217.diff ⟨3, by decide⟩ = e13597 := (congrArg₂ Expr.smartAdd derivative_1200_3 derivative_1216_3).trans (by with_unfolding_all rfl)

theorem derivative_1218_3 : e1218.diff ⟨3, by decide⟩ = e13600 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_3) (congrArg (Expr.smartMul e1217) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1219_3 : e1219.diff ⟨3, by decide⟩ = e13601 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_3) (congrArg (Expr.smartMul e1211) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1220_3 : e1220.diff ⟨3, by decide⟩ = e13602 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_3) (congrArg (Expr.smartMul e1207) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1221_3 : e1221.diff ⟨3, by decide⟩ = e13603 := (congrArg Expr.smartNeg derivative_1220_3).trans (by with_unfolding_all rfl)

theorem derivative_1222_3 : e1222.diff ⟨3, by decide⟩ = e13604 := (congrArg₂ Expr.smartAdd derivative_1219_3 derivative_1221_3).trans (by with_unfolding_all rfl)

theorem derivative_1223_3 : e1223.diff ⟨3, by decide⟩ = e13607 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_3) (congrArg (Expr.smartMul e1222) derivative_111_3)).trans (by with_unfolding_all rfl)

theorem derivative_1224_3 : e1224.diff ⟨3, by decide⟩ = e13608 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_3) (congrArg (Expr.smartMul e1207) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1225_3 : e1225.diff ⟨3, by decide⟩ = e13609 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_3) (congrArg (Expr.smartMul e1211) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1226_3 : e1226.diff ⟨3, by decide⟩ = e13610 := (congrArg₂ Expr.smartAdd derivative_1224_3 derivative_1225_3).trans (by with_unfolding_all rfl)

theorem derivative_1227_3 : e1227.diff ⟨3, by decide⟩ = e13613 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_3) (congrArg (Expr.smartMul e1226) derivative_104_3)).trans (by with_unfolding_all rfl)

theorem derivative_1228_3 : e1228.diff ⟨3, by decide⟩ = e13614 := (congrArg₂ Expr.smartAdd derivative_1227_3 derivative_1227_3).trans (by with_unfolding_all rfl)

theorem derivative_1229_3 : e1229.diff ⟨3, by decide⟩ = e13615 := (congrArg Expr.smartNeg derivative_1228_3).trans (by with_unfolding_all rfl)

theorem derivative_1230_3 : e1230.diff ⟨3, by decide⟩ = e13618 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_3) (congrArg (Expr.smartMul e1229) derivative_235_3)).trans (by with_unfolding_all rfl)

theorem derivative_1231_3 : e1231.diff ⟨3, by decide⟩ = e13619 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_3) (congrArg (Expr.smartMul e1230) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1232_3 : e1232.diff ⟨3, by decide⟩ = e13620 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_3) (congrArg (Expr.smartMul e1226) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1233_3 : e1233.diff ⟨3, by decide⟩ = e13621 := (congrArg₂ Expr.smartAdd derivative_1231_3 derivative_1232_3).trans (by with_unfolding_all rfl)

theorem derivative_1234_3 : e1234.diff ⟨3, by decide⟩ = e13624 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_3) (congrArg (Expr.smartMul e1233) derivative_115_3)).trans (by with_unfolding_all rfl)

theorem derivative_1235_3 : e1235.diff ⟨3, by decide⟩ = e13625 := (congrArg₂ Expr.smartAdd derivative_1223_3 derivative_1234_3).trans (by with_unfolding_all rfl)

theorem derivative_1236_3 : e1236.diff ⟨3, by decide⟩ = e13628 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_3) (congrArg (Expr.smartMul e1235) derivative_229_3)).trans (by with_unfolding_all rfl)

theorem derivative_1237_3 : e1237.diff ⟨3, by decide⟩ = e13631 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_3) (congrArg (Expr.smartMul e1236) derivative_122_3)).trans (by with_unfolding_all rfl)

theorem derivative_1238_3 : e1238.diff ⟨3, by decide⟩ = e13634 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_3) (congrArg (Expr.smartMul e1230) derivative_97_3)).trans (by with_unfolding_all rfl)

theorem derivative_1239_3 : e1239.diff ⟨3, by decide⟩ = e13637 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_3) (congrArg (Expr.smartMul e1211) derivative_108_3)).trans (by with_unfolding_all rfl)

theorem derivative_1240_3 : e1240.diff ⟨3, by decide⟩ = e13638 := (congrArg₂ Expr.smartAdd derivative_1238_3 derivative_1239_3).trans (by with_unfolding_all rfl)

theorem derivative_1241_3 : e1241.diff ⟨3, by decide⟩ = e13641 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_3) (congrArg (Expr.smartMul e1240) derivative_124_3)).trans (by with_unfolding_all rfl)

theorem derivative_1242_3 : e1242.diff ⟨3, by decide⟩ = e13642 := (congrArg₂ Expr.smartAdd derivative_1237_3 derivative_1241_3).trans (by with_unfolding_all rfl)

theorem derivative_1243_3 : e1243.diff ⟨3, by decide⟩ = e13645 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_3) (congrArg (Expr.smartMul e1242) derivative_129_3)).trans (by with_unfolding_all rfl)

theorem derivative_1244_3 : e1244.diff ⟨3, by decide⟩ = e13646 := (congrArg₂ Expr.smartAdd derivative_1218_3 derivative_1243_3).trans (by with_unfolding_all rfl)

theorem derivative_1245_3 : e1245.diff ⟨3, by decide⟩ = e13649 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_3) (congrArg (Expr.smartMul e1233) derivative_238_3)).trans (by with_unfolding_all rfl)

theorem derivative_1246_3 : e1246.diff ⟨3, by decide⟩ = e13652 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_3) (congrArg (Expr.smartMul e1245) derivative_119_3)).trans (by with_unfolding_all rfl)

theorem derivative_1247_3 : e1247.diff ⟨3, by decide⟩ = e13653 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_3) (congrArg (Expr.smartMul e1226) derivative_101_3)).trans (by with_unfolding_all rfl)

theorem derivative_1248_3 : e1248.diff ⟨3, by decide⟩ = e13654 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_3) (congrArg (Expr.smartMul e1230) derivative_86_3)).trans (by with_unfolding_all rfl)

theorem derivative_1249_3 : e1249.diff ⟨3, by decide⟩ = e13655 := (congrArg Expr.smartNeg derivative_1248_3).trans (by with_unfolding_all rfl)

theorem derivative_1250_3 : e1250.diff ⟨3, by decide⟩ = e13656 := (congrArg₂ Expr.smartAdd derivative_1247_3 derivative_1249_3).trans (by with_unfolding_all rfl)

theorem derivative_1251_3 : e1251.diff ⟨3, by decide⟩ = e13659 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_3) (congrArg (Expr.smartMul e1250) derivative_120_3)).trans (by with_unfolding_all rfl)

theorem derivative_1252_3 : e1252.diff ⟨3, by decide⟩ = e13660 := (congrArg₂ Expr.smartAdd derivative_1246_3 derivative_1251_3).trans (by with_unfolding_all rfl)

theorem derivative_1253_3 : e1253.diff ⟨3, by decide⟩ = e13661 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_3) (congrArg (Expr.smartMul e1252) derivative_73_3)).trans (by with_unfolding_all rfl)

theorem derivative_1254_3 : e1254.diff ⟨3, by decide⟩ = e13662 := (congrArg₂ Expr.smartAdd derivative_1244_3 derivative_1253_3).trans (by with_unfolding_all rfl)

theorem derivative_1255_3 : e1255.diff ⟨3, by decide⟩ = e13665 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_3) (congrArg (Expr.smartMul e1252) derivative_121_3)).trans (by with_unfolding_all rfl)

theorem derivative_1256_3 : e1256.diff ⟨3, by decide⟩ = e13666 := (congrArg₂ Expr.smartAdd derivative_1255_3 derivative_1255_3).trans (by with_unfolding_all rfl)

theorem derivative_1257_3 : e1257.diff ⟨3, by decide⟩ = e13669 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_3) (congrArg (Expr.smartMul e1256) derivative_248_3)).trans (by with_unfolding_all rfl)

theorem derivative_1258_3 : e1258.diff ⟨3, by decide⟩ = e13672 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_3) (congrArg (Expr.smartMul e1257) derivative_246_3)).trans (by with_unfolding_all rfl)

theorem derivative_1259_3 : e1259.diff ⟨3, by decide⟩ = e13675 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_3) (congrArg (Expr.smartMul e1258) derivative_121_3)).trans (by with_unfolding_all rfl)

theorem derivative_1260_3 : e1260.diff ⟨3, by decide⟩ = e13678 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_3) (congrArg (Expr.smartMul e1252) derivative_147_3)).trans (by with_unfolding_all rfl)

theorem derivative_1261_3 : e1261.diff ⟨3, by decide⟩ = e13679 := (congrArg₂ Expr.smartAdd derivative_1259_3 derivative_1260_3).trans (by with_unfolding_all rfl)

theorem derivative_1262_3 : e1262.diff ⟨3, by decide⟩ = e13682 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_3) (congrArg (Expr.smartMul e1261) derivative_148_3)).trans (by with_unfolding_all rfl)

theorem derivative_1263_3 : e1263.diff ⟨3, by decide⟩ = e13683 := (congrArg₂ Expr.smartAdd derivative_1262_3 derivative_1262_3).trans (by with_unfolding_all rfl)

theorem derivative_1264_3 : e1264.diff ⟨3, by decide⟩ = e13684 := (congrArg Expr.smartNeg derivative_1263_3).trans (by with_unfolding_all rfl)

theorem derivative_1265_3 : e1265.diff ⟨3, by decide⟩ = e13687 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_3) (congrArg (Expr.smartMul e1264) derivative_243_3)).trans (by with_unfolding_all rfl)

theorem derivative_1266_3 : e1266.diff ⟨3, by decide⟩ = e13690 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_3) (congrArg (Expr.smartMul e1265) derivative_241_3)).trans (by with_unfolding_all rfl)

theorem derivative_1267_3 : e1267.diff ⟨3, by decide⟩ = e13693 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_3) (congrArg (Expr.smartMul e1266) derivative_183_3)).trans (by with_unfolding_all rfl)

theorem derivative_1268_3 : e1268.diff ⟨3, by decide⟩ = e13694 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_3) (congrArg (Expr.smartMul e1261) derivative_67_3)).trans (by with_unfolding_all rfl)

theorem derivative_1269_3 : e1269.diff ⟨3, by decide⟩ = e13697 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_3) (congrArg (Expr.smartMul e1268) derivative_184_3)).trans (by with_unfolding_all rfl)

theorem derivative_1270_3 : e1270.diff ⟨3, by decide⟩ = e13698 := (congrArg₂ Expr.smartAdd derivative_1267_3 derivative_1269_3).trans (by with_unfolding_all rfl)

theorem derivative_1271_3 : e1271.diff ⟨3, by decide⟩ = e13699 := (congrArg₂ Expr.smartAdd derivative_1254_3 derivative_1270_3).trans (by with_unfolding_all rfl)

theorem derivative_1272_3 : e1272.diff ⟨3, by decide⟩ = e13702 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_3) (congrArg (Expr.smartMul e1271) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1273_3 : e1273.diff ⟨3, by decide⟩ = e13703 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_3) (congrArg (Expr.smartMul e1265) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1274_3 : e1274.diff ⟨3, by decide⟩ = e13704 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_3) (congrArg (Expr.smartMul e1261) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1275_3 : e1275.diff ⟨3, by decide⟩ = e13705 := (congrArg Expr.smartNeg derivative_1274_3).trans (by with_unfolding_all rfl)

theorem derivative_1276_3 : e1276.diff ⟨3, by decide⟩ = e13706 := (congrArg₂ Expr.smartAdd derivative_1273_3 derivative_1275_3).trans (by with_unfolding_all rfl)

theorem derivative_1277_3 : e1277.diff ⟨3, by decide⟩ = e13709 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_3) (congrArg (Expr.smartMul e1276) derivative_168_3)).trans (by with_unfolding_all rfl)

theorem derivative_1278_3 : e1278.diff ⟨3, by decide⟩ = e13710 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_3) (congrArg (Expr.smartMul e1261) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1279_3 : e1279.diff ⟨3, by decide⟩ = e13711 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_3) (congrArg (Expr.smartMul e1265) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1280_3 : e1280.diff ⟨3, by decide⟩ = e13712 := (congrArg₂ Expr.smartAdd derivative_1278_3 derivative_1279_3).trans (by with_unfolding_all rfl)

theorem derivative_1281_3 : e1281.diff ⟨3, by decide⟩ = e13715 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_3) (congrArg (Expr.smartMul e1280) derivative_161_3)).trans (by with_unfolding_all rfl)

theorem derivative_1282_3 : e1282.diff ⟨3, by decide⟩ = e13716 := (congrArg₂ Expr.smartAdd derivative_1281_3 derivative_1281_3).trans (by with_unfolding_all rfl)

theorem derivative_1283_3 : e1283.diff ⟨3, by decide⟩ = e13717 := (congrArg Expr.smartNeg derivative_1282_3).trans (by with_unfolding_all rfl)

theorem derivative_1284_3 : e1284.diff ⟨3, by decide⟩ = e13720 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_3) (congrArg (Expr.smartMul e1283) derivative_257_3)).trans (by with_unfolding_all rfl)

theorem derivative_1285_3 : e1285.diff ⟨3, by decide⟩ = e13721 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_3) (congrArg (Expr.smartMul e1284) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1286_3 : e1286.diff ⟨3, by decide⟩ = e13722 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_3) (congrArg (Expr.smartMul e1280) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1287_3 : e1287.diff ⟨3, by decide⟩ = e13723 := (congrArg₂ Expr.smartAdd derivative_1285_3 derivative_1286_3).trans (by with_unfolding_all rfl)

theorem derivative_1288_3 : e1288.diff ⟨3, by decide⟩ = e13726 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_3) (congrArg (Expr.smartMul e1287) derivative_172_3)).trans (by with_unfolding_all rfl)

theorem derivative_1289_3 : e1289.diff ⟨3, by decide⟩ = e13727 := (congrArg₂ Expr.smartAdd derivative_1277_3 derivative_1288_3).trans (by with_unfolding_all rfl)

theorem derivative_1290_3 : e1290.diff ⟨3, by decide⟩ = e13730 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_3) (congrArg (Expr.smartMul e1289) derivative_251_3)).trans (by with_unfolding_all rfl)

theorem derivative_1291_3 : e1291.diff ⟨3, by decide⟩ = e13733 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_3) (congrArg (Expr.smartMul e1290) derivative_179_3)).trans (by with_unfolding_all rfl)

theorem derivative_1292_3 : e1292.diff ⟨3, by decide⟩ = e13736 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_3) (congrArg (Expr.smartMul e1284) derivative_154_3)).trans (by with_unfolding_all rfl)

theorem derivative_1293_3 : e1293.diff ⟨3, by decide⟩ = e13739 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_3) (congrArg (Expr.smartMul e1265) derivative_165_3)).trans (by with_unfolding_all rfl)

theorem derivative_1294_3 : e1294.diff ⟨3, by decide⟩ = e13740 := (congrArg₂ Expr.smartAdd derivative_1292_3 derivative_1293_3).trans (by with_unfolding_all rfl)

theorem derivative_1295_3 : e1295.diff ⟨3, by decide⟩ = e13743 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_3) (congrArg (Expr.smartMul e1294) derivative_181_3)).trans (by with_unfolding_all rfl)

theorem derivative_1296_3 : e1296.diff ⟨3, by decide⟩ = e13744 := (congrArg₂ Expr.smartAdd derivative_1291_3 derivative_1295_3).trans (by with_unfolding_all rfl)

theorem derivative_1297_3 : e1297.diff ⟨3, by decide⟩ = e13747 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_3) (congrArg (Expr.smartMul e1296) derivative_186_3)).trans (by with_unfolding_all rfl)

theorem derivative_1298_3 : e1298.diff ⟨3, by decide⟩ = e13748 := (congrArg₂ Expr.smartAdd derivative_1272_3 derivative_1297_3).trans (by with_unfolding_all rfl)

theorem derivative_1299_3 : e1299.diff ⟨3, by decide⟩ = e13751 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_3) (congrArg (Expr.smartMul e1287) derivative_260_3)).trans (by with_unfolding_all rfl)

theorem derivative_1300_3 : e1300.diff ⟨3, by decide⟩ = e13754 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_3) (congrArg (Expr.smartMul e1299) derivative_176_3)).trans (by with_unfolding_all rfl)

theorem derivative_1301_3 : e1301.diff ⟨3, by decide⟩ = e13755 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_3) (congrArg (Expr.smartMul e1280) derivative_158_3)).trans (by with_unfolding_all rfl)

theorem derivative_1302_3 : e1302.diff ⟨3, by decide⟩ = e13756 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_3) (congrArg (Expr.smartMul e1284) derivative_143_3)).trans (by with_unfolding_all rfl)

theorem derivative_1303_3 : e1303.diff ⟨3, by decide⟩ = e13757 := (congrArg Expr.smartNeg derivative_1302_3).trans (by with_unfolding_all rfl)

theorem derivative_1304_3 : e1304.diff ⟨3, by decide⟩ = e13758 := (congrArg₂ Expr.smartAdd derivative_1301_3 derivative_1303_3).trans (by with_unfolding_all rfl)

theorem derivative_1305_3 : e1305.diff ⟨3, by decide⟩ = e13761 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_3) (congrArg (Expr.smartMul e1304) derivative_177_3)).trans (by with_unfolding_all rfl)

theorem derivative_1306_3 : e1306.diff ⟨3, by decide⟩ = e13762 := (congrArg₂ Expr.smartAdd derivative_1300_3 derivative_1305_3).trans (by with_unfolding_all rfl)

theorem derivative_1307_3 : e1307.diff ⟨3, by decide⟩ = e13763 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_3) (congrArg (Expr.smartMul e1306) derivative_188_3)).trans (by with_unfolding_all rfl)

theorem derivative_1308_3 : e1308.diff ⟨3, by decide⟩ = e13764 := (congrArg₂ Expr.smartAdd derivative_1298_3 derivative_1307_3).trans (by with_unfolding_all rfl)

theorem derivative_194_4 : e194.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_4).trans (by with_unfolding_all rfl)

theorem derivative_1140_4 : e1140.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_4) (congrArg (Expr.smartMul e2) derivative_194_4)).trans (by with_unfolding_all rfl)

theorem derivative_191_4 : e191.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_4) (congrArg (Expr.smartMul e6) derivative_6_4)).trans (by with_unfolding_all rfl)

theorem derivative_192_4 : e192.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_4).trans (by with_unfolding_all rfl)

theorem derivative_193_4 : e193.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_4).trans (by with_unfolding_all rfl)

theorem derivative_1141_4 : e1141.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_4) (congrArg (Expr.smartMul e1140) derivative_193_4)).trans (by with_unfolding_all rfl)

theorem derivative_1142_4 : e1142.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_4) (congrArg (Expr.smartMul e1141) derivative_5_4)).trans (by with_unfolding_all rfl)

theorem derivative_1143_4 : e1143.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_4) (congrArg (Expr.smartMul e2) derivative_6_4)).trans (by with_unfolding_all rfl)

theorem derivative_1144_4 : e1144.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_4) (congrArg (Expr.smartMul e1143) derivative_7_4)).trans (by with_unfolding_all rfl)

theorem derivative_1145_4 : e1145.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_4 derivative_1144_4).trans (by with_unfolding_all rfl)

theorem derivative_1146_4 : e1146.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_4) (congrArg (Expr.smartMul e1145) derivative_10_4)).trans (by with_unfolding_all rfl)

theorem derivative_1147_4 : e1147.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_4) (congrArg (Expr.smartMul e1145) derivative_8_4)).trans (by with_unfolding_all rfl)

theorem derivative_1148_4 : e1148.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_4 derivative_1147_4).trans (by with_unfolding_all rfl)

theorem derivative_203_4 : e203.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_4) (congrArg (Expr.smartMul e30) derivative_13_4)).trans (by with_unfolding_all rfl)

theorem derivative_204_4 : e204.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_4).trans (by with_unfolding_all rfl)

theorem derivative_1149_4 : e1149.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_4) (congrArg (Expr.smartMul e1148) derivative_204_4)).trans (by with_unfolding_all rfl)

theorem derivative_200_4 : e200.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_4) (congrArg (Expr.smartMul e30) derivative_30_4)).trans (by with_unfolding_all rfl)

theorem derivative_201_4 : e201.diff ⟨4, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_4).trans (by with_unfolding_all rfl)

theorem derivative_202_4 : e202.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_4).trans (by with_unfolding_all rfl)

theorem derivative_1150_4 : e1150.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_4) (congrArg (Expr.smartMul e1149) derivative_202_4)).trans (by with_unfolding_all rfl)

theorem derivative_1151_4 : e1151.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_4) (congrArg (Expr.smartMul e1150) derivative_8_4)).trans (by with_unfolding_all rfl)

theorem derivative_1152_4 : e1152.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_4) (congrArg (Expr.smartMul e1145) derivative_31_4)).trans (by with_unfolding_all rfl)

theorem derivative_1153_4 : e1153.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_4 derivative_1152_4).trans (by with_unfolding_all rfl)

theorem derivative_1154_4 : e1154.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_4) (congrArg (Expr.smartMul e1153) derivative_32_4)).trans (by with_unfolding_all rfl)

theorem derivative_1155_4 : e1155.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_4 derivative_1154_4).trans (by with_unfolding_all rfl)

theorem derivative_1156_4 : e1156.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_4).trans (by with_unfolding_all rfl)

theorem derivative_1157_4 : e1157.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_4) (congrArg (Expr.smartMul e1156) derivative_199_4)).trans (by with_unfolding_all rfl)

theorem derivative_1158_4 : e1158.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_4) (congrArg (Expr.smartMul e1157) derivative_197_4)).trans (by with_unfolding_all rfl)

theorem derivative_1159_4 : e1159.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_4) (congrArg (Expr.smartMul e1158) derivative_68_4)).trans (by with_unfolding_all rfl)

theorem derivative_1160_4 : e1160.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_4) (congrArg (Expr.smartMul e1153) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1161_4 : e1161.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_4) (congrArg (Expr.smartMul e1160) derivative_69_4)).trans (by with_unfolding_all rfl)

theorem derivative_1162_4 : e1162.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_4 derivative_1161_4).trans (by with_unfolding_all rfl)

theorem derivative_1163_4 : e1163.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_4 derivative_1162_4).trans (by with_unfolding_all rfl)

theorem derivative_1164_4 : e1164.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_4) (congrArg (Expr.smartMul e1163) derivative_66_4)).trans (by with_unfolding_all rfl)

theorem derivative_1165_4 : e1165.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_4) (congrArg (Expr.smartMul e1157) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1166_4 : e1166.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_4) (congrArg (Expr.smartMul e1153) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1167_4 : e1167.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_4).trans (by with_unfolding_all rfl)

theorem derivative_1168_4 : e1168.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_4 derivative_1167_4).trans (by with_unfolding_all rfl)

theorem derivative_1169_4 : e1169.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_4) (congrArg (Expr.smartMul e1168) derivative_52_4)).trans (by with_unfolding_all rfl)

theorem derivative_1170_4 : e1170.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_4) (congrArg (Expr.smartMul e1153) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1171_4 : e1171.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_4) (congrArg (Expr.smartMul e1157) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1172_4 : e1172.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_4 derivative_1171_4).trans (by with_unfolding_all rfl)

theorem derivative_1173_4 : e1173.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_4) (congrArg (Expr.smartMul e1172) derivative_45_4)).trans (by with_unfolding_all rfl)

theorem derivative_1174_4 : e1174.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_4 derivative_1173_4).trans (by with_unfolding_all rfl)

theorem derivative_1175_4 : e1175.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_4).trans (by with_unfolding_all rfl)

theorem derivative_1176_4 : e1176.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_4) (congrArg (Expr.smartMul e1175) derivative_213_4)).trans (by with_unfolding_all rfl)

theorem derivative_1177_4 : e1177.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_4) (congrArg (Expr.smartMul e1176) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1178_4 : e1178.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_4) (congrArg (Expr.smartMul e1172) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1179_4 : e1179.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_4 derivative_1178_4).trans (by with_unfolding_all rfl)

theorem derivative_1180_4 : e1180.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_4) (congrArg (Expr.smartMul e1179) derivative_56_4)).trans (by with_unfolding_all rfl)

theorem derivative_1181_4 : e1181.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_4 derivative_1180_4).trans (by with_unfolding_all rfl)

theorem derivative_1182_4 : e1182.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_4) (congrArg (Expr.smartMul e1181) derivative_207_4)).trans (by with_unfolding_all rfl)

theorem derivative_1183_4 : e1183.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_4) (congrArg (Expr.smartMul e1182) derivative_63_4)).trans (by with_unfolding_all rfl)

theorem derivative_1184_4 : e1184.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_4) (congrArg (Expr.smartMul e1176) derivative_38_4)).trans (by with_unfolding_all rfl)

theorem derivative_1185_4 : e1185.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_4) (congrArg (Expr.smartMul e1157) derivative_49_4)).trans (by with_unfolding_all rfl)

theorem derivative_1186_4 : e1186.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_4 derivative_1185_4).trans (by with_unfolding_all rfl)

theorem derivative_1187_4 : e1187.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_4) (congrArg (Expr.smartMul e1186) derivative_65_4)).trans (by with_unfolding_all rfl)

theorem derivative_1188_4 : e1188.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_4 derivative_1187_4).trans (by with_unfolding_all rfl)

theorem derivative_1189_4 : e1189.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_4) (congrArg (Expr.smartMul e1188) derivative_71_4)).trans (by with_unfolding_all rfl)

theorem derivative_1190_4 : e1190.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_4 derivative_1189_4).trans (by with_unfolding_all rfl)

theorem derivative_1191_4 : e1191.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_4) (congrArg (Expr.smartMul e1179) derivative_216_4)).trans (by with_unfolding_all rfl)

theorem derivative_1192_4 : e1192.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_4) (congrArg (Expr.smartMul e1191) derivative_60_4)).trans (by with_unfolding_all rfl)

theorem derivative_1193_4 : e1193.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_4) (congrArg (Expr.smartMul e1172) derivative_42_4)).trans (by with_unfolding_all rfl)

theorem derivative_1194_4 : e1194.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_4) (congrArg (Expr.smartMul e1176) derivative_26_4)).trans (by with_unfolding_all rfl)

theorem derivative_1195_4 : e1195.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_4).trans (by with_unfolding_all rfl)

theorem derivative_1196_4 : e1196.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_4 derivative_1195_4).trans (by with_unfolding_all rfl)

theorem derivative_1197_4 : e1197.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_4) (congrArg (Expr.smartMul e1196) derivative_61_4)).trans (by with_unfolding_all rfl)

theorem derivative_1198_4 : e1198.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_4 derivative_1197_4).trans (by with_unfolding_all rfl)

theorem derivative_1199_4 : e1199.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_4) (congrArg (Expr.smartMul e1198) derivative_73_4)).trans (by with_unfolding_all rfl)

theorem derivative_1200_4 : e1200.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_4 derivative_1199_4).trans (by with_unfolding_all rfl)

theorem derivative_1201_4 : e1201.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_4) (congrArg (Expr.smartMul e1198) derivative_62_4)).trans (by with_unfolding_all rfl)

theorem derivative_1202_4 : e1202.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_4 derivative_1201_4).trans (by with_unfolding_all rfl)

theorem derivative_1203_4 : e1203.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_4) (congrArg (Expr.smartMul e1202) derivative_226_4)).trans (by with_unfolding_all rfl)

theorem derivative_1204_4 : e1204.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_4) (congrArg (Expr.smartMul e1203) derivative_224_4)).trans (by with_unfolding_all rfl)

theorem derivative_1205_4 : e1205.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_4) (congrArg (Expr.smartMul e1204) derivative_62_4)).trans (by with_unfolding_all rfl)

theorem derivative_1206_4 : e1206.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_4) (congrArg (Expr.smartMul e1198) derivative_90_4)).trans (by with_unfolding_all rfl)

theorem derivative_1207_4 : e1207.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_4 derivative_1206_4).trans (by with_unfolding_all rfl)

theorem derivative_1208_4 : e1208.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_4) (congrArg (Expr.smartMul e1207) derivative_91_4)).trans (by with_unfolding_all rfl)

theorem derivative_1209_4 : e1209.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_4 derivative_1208_4).trans (by with_unfolding_all rfl)

theorem derivative_1210_4 : e1210.diff ⟨4, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_4).trans (by with_unfolding_all rfl)

theorem derivative_1211_4 : e1211.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_4) (congrArg (Expr.smartMul e1210) derivative_221_4)).trans (by with_unfolding_all rfl)

theorem derivative_1212_4 : e1212.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_4) (congrArg (Expr.smartMul e1211) derivative_219_4)).trans (by with_unfolding_all rfl)

theorem derivative_1213_4 : e1213.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_4) (congrArg (Expr.smartMul e1212) derivative_126_4)).trans (by with_unfolding_all rfl)

theorem derivative_1214_4 : e1214.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_4) (congrArg (Expr.smartMul e1207) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1215_4 : e1215.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_4) (congrArg (Expr.smartMul e1214) derivative_127_4)).trans (by with_unfolding_all rfl)

theorem derivative_1216_4 : e1216.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_4 derivative_1215_4).trans (by with_unfolding_all rfl)

theorem derivative_1217_4 : e1217.diff ⟨4, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_4 derivative_1216_4).trans (by with_unfolding_all rfl)

theorem derivative_1218_4 : e1218.diff ⟨4, by decide⟩ = e13765 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_4) (congrArg (Expr.smartMul e1217) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1219_4 : e1219.diff ⟨4, by decide⟩ = e13766 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_4) (congrArg (Expr.smartMul e1211) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1220_4 : e1220.diff ⟨4, by decide⟩ = e13767 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_4) (congrArg (Expr.smartMul e1207) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1221_4 : e1221.diff ⟨4, by decide⟩ = e13768 := (congrArg Expr.smartNeg derivative_1220_4).trans (by with_unfolding_all rfl)

theorem derivative_1222_4 : e1222.diff ⟨4, by decide⟩ = e13769 := (congrArg₂ Expr.smartAdd derivative_1219_4 derivative_1221_4).trans (by with_unfolding_all rfl)

theorem derivative_1223_4 : e1223.diff ⟨4, by decide⟩ = e13772 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_4) (congrArg (Expr.smartMul e1222) derivative_111_4)).trans (by with_unfolding_all rfl)

theorem derivative_1224_4 : e1224.diff ⟨4, by decide⟩ = e13773 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_4) (congrArg (Expr.smartMul e1207) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1225_4 : e1225.diff ⟨4, by decide⟩ = e13774 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_4) (congrArg (Expr.smartMul e1211) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1226_4 : e1226.diff ⟨4, by decide⟩ = e13775 := (congrArg₂ Expr.smartAdd derivative_1224_4 derivative_1225_4).trans (by with_unfolding_all rfl)

theorem derivative_1227_4 : e1227.diff ⟨4, by decide⟩ = e13778 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_4) (congrArg (Expr.smartMul e1226) derivative_104_4)).trans (by with_unfolding_all rfl)

theorem derivative_1228_4 : e1228.diff ⟨4, by decide⟩ = e13779 := (congrArg₂ Expr.smartAdd derivative_1227_4 derivative_1227_4).trans (by with_unfolding_all rfl)

theorem derivative_1229_4 : e1229.diff ⟨4, by decide⟩ = e13780 := (congrArg Expr.smartNeg derivative_1228_4).trans (by with_unfolding_all rfl)

theorem derivative_1230_4 : e1230.diff ⟨4, by decide⟩ = e13783 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_4) (congrArg (Expr.smartMul e1229) derivative_235_4)).trans (by with_unfolding_all rfl)

theorem derivative_1231_4 : e1231.diff ⟨4, by decide⟩ = e13786 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_4) (congrArg (Expr.smartMul e1230) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1232_4 : e1232.diff ⟨4, by decide⟩ = e13789 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_4) (congrArg (Expr.smartMul e1226) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1233_4 : e1233.diff ⟨4, by decide⟩ = e13790 := (congrArg₂ Expr.smartAdd derivative_1231_4 derivative_1232_4).trans (by with_unfolding_all rfl)

theorem derivative_1234_4 : e1234.diff ⟨4, by decide⟩ = e13793 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_4) (congrArg (Expr.smartMul e1233) derivative_115_4)).trans (by with_unfolding_all rfl)

theorem derivative_1235_4 : e1235.diff ⟨4, by decide⟩ = e13794 := (congrArg₂ Expr.smartAdd derivative_1223_4 derivative_1234_4).trans (by with_unfolding_all rfl)

theorem derivative_1236_4 : e1236.diff ⟨4, by decide⟩ = e13797 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_4) (congrArg (Expr.smartMul e1235) derivative_229_4)).trans (by with_unfolding_all rfl)

theorem derivative_1237_4 : e1237.diff ⟨4, by decide⟩ = e13800 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_4) (congrArg (Expr.smartMul e1236) derivative_122_4)).trans (by with_unfolding_all rfl)

theorem derivative_1238_4 : e1238.diff ⟨4, by decide⟩ = e13801 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_4) (congrArg (Expr.smartMul e1230) derivative_97_4)).trans (by with_unfolding_all rfl)

theorem derivative_1239_4 : e1239.diff ⟨4, by decide⟩ = e13802 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_4) (congrArg (Expr.smartMul e1211) derivative_108_4)).trans (by with_unfolding_all rfl)

theorem derivative_1240_4 : e1240.diff ⟨4, by decide⟩ = e13803 := (congrArg₂ Expr.smartAdd derivative_1238_4 derivative_1239_4).trans (by with_unfolding_all rfl)

theorem derivative_1241_4 : e1241.diff ⟨4, by decide⟩ = e13806 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_4) (congrArg (Expr.smartMul e1240) derivative_124_4)).trans (by with_unfolding_all rfl)

theorem derivative_1242_4 : e1242.diff ⟨4, by decide⟩ = e13807 := (congrArg₂ Expr.smartAdd derivative_1237_4 derivative_1241_4).trans (by with_unfolding_all rfl)

theorem derivative_1243_4 : e1243.diff ⟨4, by decide⟩ = e13808 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_4) (congrArg (Expr.smartMul e1242) derivative_129_4)).trans (by with_unfolding_all rfl)

theorem derivative_1244_4 : e1244.diff ⟨4, by decide⟩ = e13809 := (congrArg₂ Expr.smartAdd derivative_1218_4 derivative_1243_4).trans (by with_unfolding_all rfl)

theorem derivative_1245_4 : e1245.diff ⟨4, by decide⟩ = e13812 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_4) (congrArg (Expr.smartMul e1233) derivative_238_4)).trans (by with_unfolding_all rfl)

theorem derivative_1246_4 : e1246.diff ⟨4, by decide⟩ = e13815 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_4) (congrArg (Expr.smartMul e1245) derivative_119_4)).trans (by with_unfolding_all rfl)

theorem derivative_1247_4 : e1247.diff ⟨4, by decide⟩ = e13818 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_4) (congrArg (Expr.smartMul e1226) derivative_101_4)).trans (by with_unfolding_all rfl)

theorem derivative_1248_4 : e1248.diff ⟨4, by decide⟩ = e13821 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_4) (congrArg (Expr.smartMul e1230) derivative_86_4)).trans (by with_unfolding_all rfl)

theorem derivative_1249_4 : e1249.diff ⟨4, by decide⟩ = e13822 := (congrArg Expr.smartNeg derivative_1248_4).trans (by with_unfolding_all rfl)

theorem derivative_1250_4 : e1250.diff ⟨4, by decide⟩ = e13823 := (congrArg₂ Expr.smartAdd derivative_1247_4 derivative_1249_4).trans (by with_unfolding_all rfl)

theorem derivative_1251_4 : e1251.diff ⟨4, by decide⟩ = e13826 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_4) (congrArg (Expr.smartMul e1250) derivative_120_4)).trans (by with_unfolding_all rfl)

theorem derivative_1252_4 : e1252.diff ⟨4, by decide⟩ = e13827 := (congrArg₂ Expr.smartAdd derivative_1246_4 derivative_1251_4).trans (by with_unfolding_all rfl)

theorem derivative_1253_4 : e1253.diff ⟨4, by decide⟩ = e13828 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_4) (congrArg (Expr.smartMul e1252) derivative_73_4)).trans (by with_unfolding_all rfl)

theorem derivative_1254_4 : e1254.diff ⟨4, by decide⟩ = e13829 := (congrArg₂ Expr.smartAdd derivative_1244_4 derivative_1253_4).trans (by with_unfolding_all rfl)

theorem derivative_1255_4 : e1255.diff ⟨4, by decide⟩ = e13832 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_4) (congrArg (Expr.smartMul e1252) derivative_121_4)).trans (by with_unfolding_all rfl)

theorem derivative_1256_4 : e1256.diff ⟨4, by decide⟩ = e13833 := (congrArg₂ Expr.smartAdd derivative_1255_4 derivative_1255_4).trans (by with_unfolding_all rfl)

theorem derivative_1257_4 : e1257.diff ⟨4, by decide⟩ = e13836 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_4) (congrArg (Expr.smartMul e1256) derivative_248_4)).trans (by with_unfolding_all rfl)

theorem derivative_1258_4 : e1258.diff ⟨4, by decide⟩ = e13839 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_4) (congrArg (Expr.smartMul e1257) derivative_246_4)).trans (by with_unfolding_all rfl)

theorem derivative_1259_4 : e1259.diff ⟨4, by decide⟩ = e13842 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_4) (congrArg (Expr.smartMul e1258) derivative_121_4)).trans (by with_unfolding_all rfl)

theorem derivative_1260_4 : e1260.diff ⟨4, by decide⟩ = e13845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_4) (congrArg (Expr.smartMul e1252) derivative_147_4)).trans (by with_unfolding_all rfl)

theorem derivative_1261_4 : e1261.diff ⟨4, by decide⟩ = e13846 := (congrArg₂ Expr.smartAdd derivative_1259_4 derivative_1260_4).trans (by with_unfolding_all rfl)

theorem derivative_1262_4 : e1262.diff ⟨4, by decide⟩ = e13849 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_4) (congrArg (Expr.smartMul e1261) derivative_148_4)).trans (by with_unfolding_all rfl)

theorem derivative_1263_4 : e1263.diff ⟨4, by decide⟩ = e13850 := (congrArg₂ Expr.smartAdd derivative_1262_4 derivative_1262_4).trans (by with_unfolding_all rfl)

theorem derivative_1264_4 : e1264.diff ⟨4, by decide⟩ = e13851 := (congrArg Expr.smartNeg derivative_1263_4).trans (by with_unfolding_all rfl)

theorem derivative_1265_4 : e1265.diff ⟨4, by decide⟩ = e13854 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_4) (congrArg (Expr.smartMul e1264) derivative_243_4)).trans (by with_unfolding_all rfl)

theorem derivative_1266_4 : e1266.diff ⟨4, by decide⟩ = e13857 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_4) (congrArg (Expr.smartMul e1265) derivative_241_4)).trans (by with_unfolding_all rfl)

theorem derivative_1267_4 : e1267.diff ⟨4, by decide⟩ = e13860 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_4) (congrArg (Expr.smartMul e1266) derivative_183_4)).trans (by with_unfolding_all rfl)

theorem derivative_1268_4 : e1268.diff ⟨4, by decide⟩ = e13861 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_4) (congrArg (Expr.smartMul e1261) derivative_67_4)).trans (by with_unfolding_all rfl)

theorem derivative_1269_4 : e1269.diff ⟨4, by decide⟩ = e13864 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_4) (congrArg (Expr.smartMul e1268) derivative_184_4)).trans (by with_unfolding_all rfl)

theorem derivative_1270_4 : e1270.diff ⟨4, by decide⟩ = e13865 := (congrArg₂ Expr.smartAdd derivative_1267_4 derivative_1269_4).trans (by with_unfolding_all rfl)

theorem derivative_1271_4 : e1271.diff ⟨4, by decide⟩ = e13866 := (congrArg₂ Expr.smartAdd derivative_1254_4 derivative_1270_4).trans (by with_unfolding_all rfl)

theorem derivative_1272_4 : e1272.diff ⟨4, by decide⟩ = e13869 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_4) (congrArg (Expr.smartMul e1271) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1273_4 : e1273.diff ⟨4, by decide⟩ = e13870 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_4) (congrArg (Expr.smartMul e1265) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1274_4 : e1274.diff ⟨4, by decide⟩ = e13871 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_4) (congrArg (Expr.smartMul e1261) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1275_4 : e1275.diff ⟨4, by decide⟩ = e13872 := (congrArg Expr.smartNeg derivative_1274_4).trans (by with_unfolding_all rfl)

theorem derivative_1276_4 : e1276.diff ⟨4, by decide⟩ = e13873 := (congrArg₂ Expr.smartAdd derivative_1273_4 derivative_1275_4).trans (by with_unfolding_all rfl)

theorem derivative_1277_4 : e1277.diff ⟨4, by decide⟩ = e13876 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_4) (congrArg (Expr.smartMul e1276) derivative_168_4)).trans (by with_unfolding_all rfl)

theorem derivative_1278_4 : e1278.diff ⟨4, by decide⟩ = e13877 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_4) (congrArg (Expr.smartMul e1261) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1279_4 : e1279.diff ⟨4, by decide⟩ = e13878 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_4) (congrArg (Expr.smartMul e1265) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1280_4 : e1280.diff ⟨4, by decide⟩ = e13879 := (congrArg₂ Expr.smartAdd derivative_1278_4 derivative_1279_4).trans (by with_unfolding_all rfl)

theorem derivative_1281_4 : e1281.diff ⟨4, by decide⟩ = e13882 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_4) (congrArg (Expr.smartMul e1280) derivative_161_4)).trans (by with_unfolding_all rfl)

theorem derivative_1282_4 : e1282.diff ⟨4, by decide⟩ = e13883 := (congrArg₂ Expr.smartAdd derivative_1281_4 derivative_1281_4).trans (by with_unfolding_all rfl)

theorem derivative_1283_4 : e1283.diff ⟨4, by decide⟩ = e13884 := (congrArg Expr.smartNeg derivative_1282_4).trans (by with_unfolding_all rfl)

theorem derivative_1284_4 : e1284.diff ⟨4, by decide⟩ = e13887 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_4) (congrArg (Expr.smartMul e1283) derivative_257_4)).trans (by with_unfolding_all rfl)

theorem derivative_1285_4 : e1285.diff ⟨4, by decide⟩ = e13888 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_4) (congrArg (Expr.smartMul e1284) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1286_4 : e1286.diff ⟨4, by decide⟩ = e13889 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_4) (congrArg (Expr.smartMul e1280) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1287_4 : e1287.diff ⟨4, by decide⟩ = e13890 := (congrArg₂ Expr.smartAdd derivative_1285_4 derivative_1286_4).trans (by with_unfolding_all rfl)

theorem derivative_1288_4 : e1288.diff ⟨4, by decide⟩ = e13893 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_4) (congrArg (Expr.smartMul e1287) derivative_172_4)).trans (by with_unfolding_all rfl)

theorem derivative_1289_4 : e1289.diff ⟨4, by decide⟩ = e13894 := (congrArg₂ Expr.smartAdd derivative_1277_4 derivative_1288_4).trans (by with_unfolding_all rfl)

theorem derivative_1290_4 : e1290.diff ⟨4, by decide⟩ = e13897 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_4) (congrArg (Expr.smartMul e1289) derivative_251_4)).trans (by with_unfolding_all rfl)

theorem derivative_1291_4 : e1291.diff ⟨4, by decide⟩ = e13900 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_4) (congrArg (Expr.smartMul e1290) derivative_179_4)).trans (by with_unfolding_all rfl)

theorem derivative_1292_4 : e1292.diff ⟨4, by decide⟩ = e13903 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_4) (congrArg (Expr.smartMul e1284) derivative_154_4)).trans (by with_unfolding_all rfl)

theorem derivative_1293_4 : e1293.diff ⟨4, by decide⟩ = e13906 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_4) (congrArg (Expr.smartMul e1265) derivative_165_4)).trans (by with_unfolding_all rfl)

theorem derivative_1294_4 : e1294.diff ⟨4, by decide⟩ = e13907 := (congrArg₂ Expr.smartAdd derivative_1292_4 derivative_1293_4).trans (by with_unfolding_all rfl)

theorem derivative_1295_4 : e1295.diff ⟨4, by decide⟩ = e13910 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_4) (congrArg (Expr.smartMul e1294) derivative_181_4)).trans (by with_unfolding_all rfl)

theorem derivative_1296_4 : e1296.diff ⟨4, by decide⟩ = e13911 := (congrArg₂ Expr.smartAdd derivative_1291_4 derivative_1295_4).trans (by with_unfolding_all rfl)

theorem derivative_1297_4 : e1297.diff ⟨4, by decide⟩ = e13914 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_4) (congrArg (Expr.smartMul e1296) derivative_186_4)).trans (by with_unfolding_all rfl)

theorem derivative_1298_4 : e1298.diff ⟨4, by decide⟩ = e13915 := (congrArg₂ Expr.smartAdd derivative_1272_4 derivative_1297_4).trans (by with_unfolding_all rfl)

theorem derivative_1299_4 : e1299.diff ⟨4, by decide⟩ = e13918 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_4) (congrArg (Expr.smartMul e1287) derivative_260_4)).trans (by with_unfolding_all rfl)

theorem derivative_1300_4 : e1300.diff ⟨4, by decide⟩ = e13921 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_4) (congrArg (Expr.smartMul e1299) derivative_176_4)).trans (by with_unfolding_all rfl)

theorem derivative_1301_4 : e1301.diff ⟨4, by decide⟩ = e13922 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_4) (congrArg (Expr.smartMul e1280) derivative_158_4)).trans (by with_unfolding_all rfl)

theorem derivative_1302_4 : e1302.diff ⟨4, by decide⟩ = e13923 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_4) (congrArg (Expr.smartMul e1284) derivative_143_4)).trans (by with_unfolding_all rfl)

theorem derivative_1303_4 : e1303.diff ⟨4, by decide⟩ = e13924 := (congrArg Expr.smartNeg derivative_1302_4).trans (by with_unfolding_all rfl)

theorem derivative_1304_4 : e1304.diff ⟨4, by decide⟩ = e13925 := (congrArg₂ Expr.smartAdd derivative_1301_4 derivative_1303_4).trans (by with_unfolding_all rfl)

theorem derivative_1305_4 : e1305.diff ⟨4, by decide⟩ = e13928 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_4) (congrArg (Expr.smartMul e1304) derivative_177_4)).trans (by with_unfolding_all rfl)

theorem derivative_1306_4 : e1306.diff ⟨4, by decide⟩ = e13929 := (congrArg₂ Expr.smartAdd derivative_1300_4 derivative_1305_4).trans (by with_unfolding_all rfl)

theorem derivative_1307_4 : e1307.diff ⟨4, by decide⟩ = e13930 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_4) (congrArg (Expr.smartMul e1306) derivative_188_4)).trans (by with_unfolding_all rfl)

theorem derivative_1308_4 : e1308.diff ⟨4, by decide⟩ = e13931 := (congrArg₂ Expr.smartAdd derivative_1298_4 derivative_1307_4).trans (by with_unfolding_all rfl)

theorem derivative_194_5 : e194.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_5).trans (by with_unfolding_all rfl)

theorem derivative_1140_5 : e1140.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_5) (congrArg (Expr.smartMul e2) derivative_194_5)).trans (by with_unfolding_all rfl)

theorem derivative_191_5 : e191.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_5) (congrArg (Expr.smartMul e6) derivative_6_5)).trans (by with_unfolding_all rfl)

theorem derivative_192_5 : e192.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_5).trans (by with_unfolding_all rfl)

theorem derivative_193_5 : e193.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_5).trans (by with_unfolding_all rfl)

theorem derivative_1141_5 : e1141.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_5) (congrArg (Expr.smartMul e1140) derivative_193_5)).trans (by with_unfolding_all rfl)

theorem derivative_1142_5 : e1142.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_5) (congrArg (Expr.smartMul e1141) derivative_5_5)).trans (by with_unfolding_all rfl)

theorem derivative_1143_5 : e1143.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_5) (congrArg (Expr.smartMul e2) derivative_6_5)).trans (by with_unfolding_all rfl)

theorem derivative_1144_5 : e1144.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_5) (congrArg (Expr.smartMul e1143) derivative_7_5)).trans (by with_unfolding_all rfl)

theorem derivative_1145_5 : e1145.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_5 derivative_1144_5).trans (by with_unfolding_all rfl)

theorem derivative_1146_5 : e1146.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_5) (congrArg (Expr.smartMul e1145) derivative_10_5)).trans (by with_unfolding_all rfl)

theorem derivative_1147_5 : e1147.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_5) (congrArg (Expr.smartMul e1145) derivative_8_5)).trans (by with_unfolding_all rfl)

theorem derivative_1148_5 : e1148.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_5 derivative_1147_5).trans (by with_unfolding_all rfl)

theorem derivative_203_5 : e203.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_5) (congrArg (Expr.smartMul e30) derivative_13_5)).trans (by with_unfolding_all rfl)

theorem derivative_204_5 : e204.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_5).trans (by with_unfolding_all rfl)

theorem derivative_1149_5 : e1149.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_5) (congrArg (Expr.smartMul e1148) derivative_204_5)).trans (by with_unfolding_all rfl)

theorem derivative_200_5 : e200.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_5) (congrArg (Expr.smartMul e30) derivative_30_5)).trans (by with_unfolding_all rfl)

theorem derivative_201_5 : e201.diff ⟨5, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_5).trans (by with_unfolding_all rfl)

theorem derivative_202_5 : e202.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_5).trans (by with_unfolding_all rfl)

theorem derivative_1150_5 : e1150.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_5) (congrArg (Expr.smartMul e1149) derivative_202_5)).trans (by with_unfolding_all rfl)

theorem derivative_1151_5 : e1151.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_5) (congrArg (Expr.smartMul e1150) derivative_8_5)).trans (by with_unfolding_all rfl)

theorem derivative_1152_5 : e1152.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_5) (congrArg (Expr.smartMul e1145) derivative_31_5)).trans (by with_unfolding_all rfl)

theorem derivative_1153_5 : e1153.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_5 derivative_1152_5).trans (by with_unfolding_all rfl)

theorem derivative_1154_5 : e1154.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_5) (congrArg (Expr.smartMul e1153) derivative_32_5)).trans (by with_unfolding_all rfl)

theorem derivative_1155_5 : e1155.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_5 derivative_1154_5).trans (by with_unfolding_all rfl)

theorem derivative_1156_5 : e1156.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_5).trans (by with_unfolding_all rfl)

theorem derivative_1157_5 : e1157.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_5) (congrArg (Expr.smartMul e1156) derivative_199_5)).trans (by with_unfolding_all rfl)

theorem derivative_1158_5 : e1158.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_5) (congrArg (Expr.smartMul e1157) derivative_197_5)).trans (by with_unfolding_all rfl)

theorem derivative_1159_5 : e1159.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_5) (congrArg (Expr.smartMul e1158) derivative_68_5)).trans (by with_unfolding_all rfl)

theorem derivative_1160_5 : e1160.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_5) (congrArg (Expr.smartMul e1153) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1161_5 : e1161.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_5) (congrArg (Expr.smartMul e1160) derivative_69_5)).trans (by with_unfolding_all rfl)

theorem derivative_1162_5 : e1162.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_5 derivative_1161_5).trans (by with_unfolding_all rfl)

theorem derivative_1163_5 : e1163.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_5 derivative_1162_5).trans (by with_unfolding_all rfl)

theorem derivative_1164_5 : e1164.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_5) (congrArg (Expr.smartMul e1163) derivative_66_5)).trans (by with_unfolding_all rfl)

theorem derivative_1165_5 : e1165.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_5) (congrArg (Expr.smartMul e1157) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1166_5 : e1166.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_5) (congrArg (Expr.smartMul e1153) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1167_5 : e1167.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_5).trans (by with_unfolding_all rfl)

theorem derivative_1168_5 : e1168.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_5 derivative_1167_5).trans (by with_unfolding_all rfl)

theorem derivative_1169_5 : e1169.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_5) (congrArg (Expr.smartMul e1168) derivative_52_5)).trans (by with_unfolding_all rfl)

theorem derivative_1170_5 : e1170.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_5) (congrArg (Expr.smartMul e1153) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1171_5 : e1171.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_5) (congrArg (Expr.smartMul e1157) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1172_5 : e1172.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_5 derivative_1171_5).trans (by with_unfolding_all rfl)

theorem derivative_1173_5 : e1173.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_5) (congrArg (Expr.smartMul e1172) derivative_45_5)).trans (by with_unfolding_all rfl)

theorem derivative_1174_5 : e1174.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_5 derivative_1173_5).trans (by with_unfolding_all rfl)

theorem derivative_1175_5 : e1175.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_5).trans (by with_unfolding_all rfl)

theorem derivative_1176_5 : e1176.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_5) (congrArg (Expr.smartMul e1175) derivative_213_5)).trans (by with_unfolding_all rfl)

theorem derivative_1177_5 : e1177.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_5) (congrArg (Expr.smartMul e1176) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1178_5 : e1178.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_5) (congrArg (Expr.smartMul e1172) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1179_5 : e1179.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_5 derivative_1178_5).trans (by with_unfolding_all rfl)

theorem derivative_1180_5 : e1180.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_5) (congrArg (Expr.smartMul e1179) derivative_56_5)).trans (by with_unfolding_all rfl)

theorem derivative_1181_5 : e1181.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_5 derivative_1180_5).trans (by with_unfolding_all rfl)

theorem derivative_1182_5 : e1182.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_5) (congrArg (Expr.smartMul e1181) derivative_207_5)).trans (by with_unfolding_all rfl)

theorem derivative_1183_5 : e1183.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_5) (congrArg (Expr.smartMul e1182) derivative_63_5)).trans (by with_unfolding_all rfl)

theorem derivative_1184_5 : e1184.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_5) (congrArg (Expr.smartMul e1176) derivative_38_5)).trans (by with_unfolding_all rfl)

theorem derivative_1185_5 : e1185.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_5) (congrArg (Expr.smartMul e1157) derivative_49_5)).trans (by with_unfolding_all rfl)

theorem derivative_1186_5 : e1186.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_5 derivative_1185_5).trans (by with_unfolding_all rfl)

theorem derivative_1187_5 : e1187.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_5) (congrArg (Expr.smartMul e1186) derivative_65_5)).trans (by with_unfolding_all rfl)

theorem derivative_1188_5 : e1188.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_5 derivative_1187_5).trans (by with_unfolding_all rfl)

theorem derivative_1189_5 : e1189.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_5) (congrArg (Expr.smartMul e1188) derivative_71_5)).trans (by with_unfolding_all rfl)

theorem derivative_1190_5 : e1190.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_5 derivative_1189_5).trans (by with_unfolding_all rfl)

theorem derivative_1191_5 : e1191.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_5) (congrArg (Expr.smartMul e1179) derivative_216_5)).trans (by with_unfolding_all rfl)

theorem derivative_1192_5 : e1192.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_5) (congrArg (Expr.smartMul e1191) derivative_60_5)).trans (by with_unfolding_all rfl)

theorem derivative_1193_5 : e1193.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_5) (congrArg (Expr.smartMul e1172) derivative_42_5)).trans (by with_unfolding_all rfl)

theorem derivative_1194_5 : e1194.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_5) (congrArg (Expr.smartMul e1176) derivative_26_5)).trans (by with_unfolding_all rfl)

theorem derivative_1195_5 : e1195.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_5).trans (by with_unfolding_all rfl)

theorem derivative_1196_5 : e1196.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_5 derivative_1195_5).trans (by with_unfolding_all rfl)

theorem derivative_1197_5 : e1197.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_5) (congrArg (Expr.smartMul e1196) derivative_61_5)).trans (by with_unfolding_all rfl)

theorem derivative_1198_5 : e1198.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_5 derivative_1197_5).trans (by with_unfolding_all rfl)

theorem derivative_1199_5 : e1199.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_5) (congrArg (Expr.smartMul e1198) derivative_73_5)).trans (by with_unfolding_all rfl)

theorem derivative_1200_5 : e1200.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_5 derivative_1199_5).trans (by with_unfolding_all rfl)

theorem derivative_1201_5 : e1201.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_5) (congrArg (Expr.smartMul e1198) derivative_62_5)).trans (by with_unfolding_all rfl)

theorem derivative_1202_5 : e1202.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_5 derivative_1201_5).trans (by with_unfolding_all rfl)

theorem derivative_1203_5 : e1203.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_5) (congrArg (Expr.smartMul e1202) derivative_226_5)).trans (by with_unfolding_all rfl)

theorem derivative_1204_5 : e1204.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_5) (congrArg (Expr.smartMul e1203) derivative_224_5)).trans (by with_unfolding_all rfl)

theorem derivative_1205_5 : e1205.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_5) (congrArg (Expr.smartMul e1204) derivative_62_5)).trans (by with_unfolding_all rfl)

theorem derivative_1206_5 : e1206.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_5) (congrArg (Expr.smartMul e1198) derivative_90_5)).trans (by with_unfolding_all rfl)

theorem derivative_1207_5 : e1207.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_5 derivative_1206_5).trans (by with_unfolding_all rfl)

theorem derivative_1208_5 : e1208.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_5) (congrArg (Expr.smartMul e1207) derivative_91_5)).trans (by with_unfolding_all rfl)

theorem derivative_1209_5 : e1209.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_5 derivative_1208_5).trans (by with_unfolding_all rfl)

theorem derivative_1210_5 : e1210.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_5).trans (by with_unfolding_all rfl)

theorem derivative_1211_5 : e1211.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_5) (congrArg (Expr.smartMul e1210) derivative_221_5)).trans (by with_unfolding_all rfl)

theorem derivative_1212_5 : e1212.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_5) (congrArg (Expr.smartMul e1211) derivative_219_5)).trans (by with_unfolding_all rfl)

theorem derivative_1213_5 : e1213.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_5) (congrArg (Expr.smartMul e1212) derivative_126_5)).trans (by with_unfolding_all rfl)

theorem derivative_1214_5 : e1214.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_5) (congrArg (Expr.smartMul e1207) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1215_5 : e1215.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_5) (congrArg (Expr.smartMul e1214) derivative_127_5)).trans (by with_unfolding_all rfl)

theorem derivative_1216_5 : e1216.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_5 derivative_1215_5).trans (by with_unfolding_all rfl)

theorem derivative_1217_5 : e1217.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_5 derivative_1216_5).trans (by with_unfolding_all rfl)

theorem derivative_1218_5 : e1218.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_5) (congrArg (Expr.smartMul e1217) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1219_5 : e1219.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_5) (congrArg (Expr.smartMul e1211) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1220_5 : e1220.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_5) (congrArg (Expr.smartMul e1207) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1221_5 : e1221.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_5).trans (by with_unfolding_all rfl)

theorem derivative_1222_5 : e1222.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_5 derivative_1221_5).trans (by with_unfolding_all rfl)

theorem derivative_1223_5 : e1223.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_5) (congrArg (Expr.smartMul e1222) derivative_111_5)).trans (by with_unfolding_all rfl)

theorem derivative_1224_5 : e1224.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_5) (congrArg (Expr.smartMul e1207) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1225_5 : e1225.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_5) (congrArg (Expr.smartMul e1211) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1226_5 : e1226.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_5 derivative_1225_5).trans (by with_unfolding_all rfl)

theorem derivative_1227_5 : e1227.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_5) (congrArg (Expr.smartMul e1226) derivative_104_5)).trans (by with_unfolding_all rfl)

theorem derivative_1228_5 : e1228.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_5 derivative_1227_5).trans (by with_unfolding_all rfl)

theorem derivative_1229_5 : e1229.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_5).trans (by with_unfolding_all rfl)

theorem derivative_1230_5 : e1230.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_5) (congrArg (Expr.smartMul e1229) derivative_235_5)).trans (by with_unfolding_all rfl)

theorem derivative_1231_5 : e1231.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_5) (congrArg (Expr.smartMul e1230) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1232_5 : e1232.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_5) (congrArg (Expr.smartMul e1226) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1233_5 : e1233.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_5 derivative_1232_5).trans (by with_unfolding_all rfl)

theorem derivative_1234_5 : e1234.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_5) (congrArg (Expr.smartMul e1233) derivative_115_5)).trans (by with_unfolding_all rfl)

theorem derivative_1235_5 : e1235.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_5 derivative_1234_5).trans (by with_unfolding_all rfl)

theorem derivative_1236_5 : e1236.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_5) (congrArg (Expr.smartMul e1235) derivative_229_5)).trans (by with_unfolding_all rfl)

theorem derivative_1237_5 : e1237.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_5) (congrArg (Expr.smartMul e1236) derivative_122_5)).trans (by with_unfolding_all rfl)

theorem derivative_1238_5 : e1238.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_5) (congrArg (Expr.smartMul e1230) derivative_97_5)).trans (by with_unfolding_all rfl)

theorem derivative_1239_5 : e1239.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_5) (congrArg (Expr.smartMul e1211) derivative_108_5)).trans (by with_unfolding_all rfl)

theorem derivative_1240_5 : e1240.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_5 derivative_1239_5).trans (by with_unfolding_all rfl)

theorem derivative_1241_5 : e1241.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_5) (congrArg (Expr.smartMul e1240) derivative_124_5)).trans (by with_unfolding_all rfl)

theorem derivative_1242_5 : e1242.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_5 derivative_1241_5).trans (by with_unfolding_all rfl)

theorem derivative_1243_5 : e1243.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_5) (congrArg (Expr.smartMul e1242) derivative_129_5)).trans (by with_unfolding_all rfl)

theorem derivative_1244_5 : e1244.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_5 derivative_1243_5).trans (by with_unfolding_all rfl)

theorem derivative_1245_5 : e1245.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_5) (congrArg (Expr.smartMul e1233) derivative_238_5)).trans (by with_unfolding_all rfl)

theorem derivative_1246_5 : e1246.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_5) (congrArg (Expr.smartMul e1245) derivative_119_5)).trans (by with_unfolding_all rfl)

theorem derivative_1247_5 : e1247.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_5) (congrArg (Expr.smartMul e1226) derivative_101_5)).trans (by with_unfolding_all rfl)

theorem derivative_1248_5 : e1248.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_5) (congrArg (Expr.smartMul e1230) derivative_86_5)).trans (by with_unfolding_all rfl)

theorem derivative_1249_5 : e1249.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_5).trans (by with_unfolding_all rfl)

theorem derivative_1250_5 : e1250.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_5 derivative_1249_5).trans (by with_unfolding_all rfl)

theorem derivative_1251_5 : e1251.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_5) (congrArg (Expr.smartMul e1250) derivative_120_5)).trans (by with_unfolding_all rfl)

theorem derivative_1252_5 : e1252.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_5 derivative_1251_5).trans (by with_unfolding_all rfl)

theorem derivative_1253_5 : e1253.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_5) (congrArg (Expr.smartMul e1252) derivative_73_5)).trans (by with_unfolding_all rfl)

theorem derivative_1254_5 : e1254.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_5 derivative_1253_5).trans (by with_unfolding_all rfl)

theorem derivative_1255_5 : e1255.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_5) (congrArg (Expr.smartMul e1252) derivative_121_5)).trans (by with_unfolding_all rfl)

theorem derivative_1256_5 : e1256.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_5 derivative_1255_5).trans (by with_unfolding_all rfl)

theorem derivative_1257_5 : e1257.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_5) (congrArg (Expr.smartMul e1256) derivative_248_5)).trans (by with_unfolding_all rfl)

theorem derivative_1258_5 : e1258.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_5) (congrArg (Expr.smartMul e1257) derivative_246_5)).trans (by with_unfolding_all rfl)

theorem derivative_1259_5 : e1259.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_5) (congrArg (Expr.smartMul e1258) derivative_121_5)).trans (by with_unfolding_all rfl)

theorem derivative_1260_5 : e1260.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_5) (congrArg (Expr.smartMul e1252) derivative_147_5)).trans (by with_unfolding_all rfl)

theorem derivative_1261_5 : e1261.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_5 derivative_1260_5).trans (by with_unfolding_all rfl)

theorem derivative_1262_5 : e1262.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_5) (congrArg (Expr.smartMul e1261) derivative_148_5)).trans (by with_unfolding_all rfl)

theorem derivative_1263_5 : e1263.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_5 derivative_1262_5).trans (by with_unfolding_all rfl)

theorem derivative_1264_5 : e1264.diff ⟨5, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_5).trans (by with_unfolding_all rfl)

theorem derivative_1265_5 : e1265.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_5) (congrArg (Expr.smartMul e1264) derivative_243_5)).trans (by with_unfolding_all rfl)

theorem derivative_1266_5 : e1266.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_5) (congrArg (Expr.smartMul e1265) derivative_241_5)).trans (by with_unfolding_all rfl)

theorem derivative_1267_5 : e1267.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_5) (congrArg (Expr.smartMul e1266) derivative_183_5)).trans (by with_unfolding_all rfl)

theorem derivative_1268_5 : e1268.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_5) (congrArg (Expr.smartMul e1261) derivative_67_5)).trans (by with_unfolding_all rfl)

theorem derivative_1269_5 : e1269.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_5) (congrArg (Expr.smartMul e1268) derivative_184_5)).trans (by with_unfolding_all rfl)

theorem derivative_1270_5 : e1270.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_5 derivative_1269_5).trans (by with_unfolding_all rfl)

theorem derivative_1271_5 : e1271.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_5 derivative_1270_5).trans (by with_unfolding_all rfl)

theorem derivative_1272_5 : e1272.diff ⟨5, by decide⟩ = e13932 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_5) (congrArg (Expr.smartMul e1271) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1273_5 : e1273.diff ⟨5, by decide⟩ = e13933 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_5) (congrArg (Expr.smartMul e1265) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1274_5 : e1274.diff ⟨5, by decide⟩ = e13934 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_5) (congrArg (Expr.smartMul e1261) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1275_5 : e1275.diff ⟨5, by decide⟩ = e13935 := (congrArg Expr.smartNeg derivative_1274_5).trans (by with_unfolding_all rfl)

theorem derivative_1276_5 : e1276.diff ⟨5, by decide⟩ = e13936 := (congrArg₂ Expr.smartAdd derivative_1273_5 derivative_1275_5).trans (by with_unfolding_all rfl)

theorem derivative_1277_5 : e1277.diff ⟨5, by decide⟩ = e13939 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_5) (congrArg (Expr.smartMul e1276) derivative_168_5)).trans (by with_unfolding_all rfl)

theorem derivative_1278_5 : e1278.diff ⟨5, by decide⟩ = e13940 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_5) (congrArg (Expr.smartMul e1261) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1279_5 : e1279.diff ⟨5, by decide⟩ = e13941 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_5) (congrArg (Expr.smartMul e1265) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1280_5 : e1280.diff ⟨5, by decide⟩ = e13942 := (congrArg₂ Expr.smartAdd derivative_1278_5 derivative_1279_5).trans (by with_unfolding_all rfl)

theorem derivative_1281_5 : e1281.diff ⟨5, by decide⟩ = e13945 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_5) (congrArg (Expr.smartMul e1280) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_1282_5 : e1282.diff ⟨5, by decide⟩ = e13946 := (congrArg₂ Expr.smartAdd derivative_1281_5 derivative_1281_5).trans (by with_unfolding_all rfl)

theorem derivative_1283_5 : e1283.diff ⟨5, by decide⟩ = e13947 := (congrArg Expr.smartNeg derivative_1282_5).trans (by with_unfolding_all rfl)

theorem derivative_1284_5 : e1284.diff ⟨5, by decide⟩ = e13950 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_5) (congrArg (Expr.smartMul e1283) derivative_257_5)).trans (by with_unfolding_all rfl)

theorem derivative_1285_5 : e1285.diff ⟨5, by decide⟩ = e13953 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_5) (congrArg (Expr.smartMul e1284) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1286_5 : e1286.diff ⟨5, by decide⟩ = e13956 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_5) (congrArg (Expr.smartMul e1280) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1287_5 : e1287.diff ⟨5, by decide⟩ = e13957 := (congrArg₂ Expr.smartAdd derivative_1285_5 derivative_1286_5).trans (by with_unfolding_all rfl)

theorem derivative_1288_5 : e1288.diff ⟨5, by decide⟩ = e13960 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_5) (congrArg (Expr.smartMul e1287) derivative_172_5)).trans (by with_unfolding_all rfl)

theorem derivative_1289_5 : e1289.diff ⟨5, by decide⟩ = e13961 := (congrArg₂ Expr.smartAdd derivative_1277_5 derivative_1288_5).trans (by with_unfolding_all rfl)

theorem derivative_1290_5 : e1290.diff ⟨5, by decide⟩ = e13964 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_5) (congrArg (Expr.smartMul e1289) derivative_251_5)).trans (by with_unfolding_all rfl)

theorem derivative_1291_5 : e1291.diff ⟨5, by decide⟩ = e13967 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_5) (congrArg (Expr.smartMul e1290) derivative_179_5)).trans (by with_unfolding_all rfl)

theorem derivative_1292_5 : e1292.diff ⟨5, by decide⟩ = e13968 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_5) (congrArg (Expr.smartMul e1284) derivative_154_5)).trans (by with_unfolding_all rfl)

theorem derivative_1293_5 : e1293.diff ⟨5, by decide⟩ = e13969 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_5) (congrArg (Expr.smartMul e1265) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_1294_5 : e1294.diff ⟨5, by decide⟩ = e13970 := (congrArg₂ Expr.smartAdd derivative_1292_5 derivative_1293_5).trans (by with_unfolding_all rfl)

theorem derivative_1295_5 : e1295.diff ⟨5, by decide⟩ = e13973 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_5) (congrArg (Expr.smartMul e1294) derivative_181_5)).trans (by with_unfolding_all rfl)

theorem derivative_1296_5 : e1296.diff ⟨5, by decide⟩ = e13974 := (congrArg₂ Expr.smartAdd derivative_1291_5 derivative_1295_5).trans (by with_unfolding_all rfl)

theorem derivative_1297_5 : e1297.diff ⟨5, by decide⟩ = e13975 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_5) (congrArg (Expr.smartMul e1296) derivative_186_5)).trans (by with_unfolding_all rfl)

theorem derivative_1298_5 : e1298.diff ⟨5, by decide⟩ = e13976 := (congrArg₂ Expr.smartAdd derivative_1272_5 derivative_1297_5).trans (by with_unfolding_all rfl)

theorem derivative_1299_5 : e1299.diff ⟨5, by decide⟩ = e13979 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_5) (congrArg (Expr.smartMul e1287) derivative_260_5)).trans (by with_unfolding_all rfl)

theorem derivative_1300_5 : e1300.diff ⟨5, by decide⟩ = e13982 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_5) (congrArg (Expr.smartMul e1299) derivative_176_5)).trans (by with_unfolding_all rfl)

theorem derivative_1301_5 : e1301.diff ⟨5, by decide⟩ = e13985 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_5) (congrArg (Expr.smartMul e1280) derivative_158_5)).trans (by with_unfolding_all rfl)

theorem derivative_1302_5 : e1302.diff ⟨5, by decide⟩ = e13988 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_5) (congrArg (Expr.smartMul e1284) derivative_143_5)).trans (by with_unfolding_all rfl)

theorem derivative_1303_5 : e1303.diff ⟨5, by decide⟩ = e13989 := (congrArg Expr.smartNeg derivative_1302_5).trans (by with_unfolding_all rfl)

theorem derivative_1304_5 : e1304.diff ⟨5, by decide⟩ = e13990 := (congrArg₂ Expr.smartAdd derivative_1301_5 derivative_1303_5).trans (by with_unfolding_all rfl)

theorem derivative_1305_5 : e1305.diff ⟨5, by decide⟩ = e13993 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_5) (congrArg (Expr.smartMul e1304) derivative_177_5)).trans (by with_unfolding_all rfl)

theorem derivative_1306_5 : e1306.diff ⟨5, by decide⟩ = e13994 := (congrArg₂ Expr.smartAdd derivative_1300_5 derivative_1305_5).trans (by with_unfolding_all rfl)

theorem derivative_1307_5 : e1307.diff ⟨5, by decide⟩ = e13995 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_5) (congrArg (Expr.smartMul e1306) derivative_188_5)).trans (by with_unfolding_all rfl)

theorem derivative_1308_5 : e1308.diff ⟨5, by decide⟩ = e13996 := (congrArg₂ Expr.smartAdd derivative_1298_5 derivative_1307_5).trans (by with_unfolding_all rfl)

theorem derivative_194_6 : e194.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_6).trans (by with_unfolding_all rfl)

theorem derivative_1140_6 : e1140.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_6) (congrArg (Expr.smartMul e2) derivative_194_6)).trans (by with_unfolding_all rfl)

theorem derivative_191_6 : e191.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_6) (congrArg (Expr.smartMul e6) derivative_6_6)).trans (by with_unfolding_all rfl)

theorem derivative_192_6 : e192.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_6).trans (by with_unfolding_all rfl)

theorem derivative_193_6 : e193.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_6).trans (by with_unfolding_all rfl)

theorem derivative_1141_6 : e1141.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_6) (congrArg (Expr.smartMul e1140) derivative_193_6)).trans (by with_unfolding_all rfl)

theorem derivative_1142_6 : e1142.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_6) (congrArg (Expr.smartMul e1141) derivative_5_6)).trans (by with_unfolding_all rfl)

theorem derivative_1143_6 : e1143.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_6) (congrArg (Expr.smartMul e2) derivative_6_6)).trans (by with_unfolding_all rfl)

theorem derivative_1144_6 : e1144.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_6) (congrArg (Expr.smartMul e1143) derivative_7_6)).trans (by with_unfolding_all rfl)

theorem derivative_1145_6 : e1145.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_6 derivative_1144_6).trans (by with_unfolding_all rfl)

theorem derivative_1146_6 : e1146.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_6) (congrArg (Expr.smartMul e1145) derivative_10_6)).trans (by with_unfolding_all rfl)

theorem derivative_1147_6 : e1147.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_6) (congrArg (Expr.smartMul e1145) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_1148_6 : e1148.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_6 derivative_1147_6).trans (by with_unfolding_all rfl)

theorem derivative_203_6 : e203.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_6) (congrArg (Expr.smartMul e30) derivative_13_6)).trans (by with_unfolding_all rfl)

theorem derivative_204_6 : e204.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_6).trans (by with_unfolding_all rfl)

theorem derivative_1149_6 : e1149.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_6) (congrArg (Expr.smartMul e1148) derivative_204_6)).trans (by with_unfolding_all rfl)

theorem derivative_200_6 : e200.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_6) (congrArg (Expr.smartMul e30) derivative_30_6)).trans (by with_unfolding_all rfl)

theorem derivative_201_6 : e201.diff ⟨6, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_6).trans (by with_unfolding_all rfl)

theorem derivative_202_6 : e202.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_6).trans (by with_unfolding_all rfl)

theorem derivative_1150_6 : e1150.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_6) (congrArg (Expr.smartMul e1149) derivative_202_6)).trans (by with_unfolding_all rfl)

theorem derivative_1151_6 : e1151.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_6) (congrArg (Expr.smartMul e1150) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_1152_6 : e1152.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_6) (congrArg (Expr.smartMul e1145) derivative_31_6)).trans (by with_unfolding_all rfl)

theorem derivative_1153_6 : e1153.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_6 derivative_1152_6).trans (by with_unfolding_all rfl)

theorem derivative_1154_6 : e1154.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_6) (congrArg (Expr.smartMul e1153) derivative_32_6)).trans (by with_unfolding_all rfl)

theorem derivative_1155_6 : e1155.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_6 derivative_1154_6).trans (by with_unfolding_all rfl)

theorem derivative_1156_6 : e1156.diff ⟨6, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_6).trans (by with_unfolding_all rfl)

theorem derivative_1157_6 : e1157.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_6) (congrArg (Expr.smartMul e1156) derivative_199_6)).trans (by with_unfolding_all rfl)

theorem derivative_1158_6 : e1158.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_6) (congrArg (Expr.smartMul e1157) derivative_197_6)).trans (by with_unfolding_all rfl)

theorem derivative_1159_6 : e1159.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_6) (congrArg (Expr.smartMul e1158) derivative_68_6)).trans (by with_unfolding_all rfl)

theorem derivative_1160_6 : e1160.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_6) (congrArg (Expr.smartMul e1153) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1161_6 : e1161.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_6) (congrArg (Expr.smartMul e1160) derivative_69_6)).trans (by with_unfolding_all rfl)

theorem derivative_1162_6 : e1162.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_6 derivative_1161_6).trans (by with_unfolding_all rfl)

theorem derivative_1163_6 : e1163.diff ⟨6, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_6 derivative_1162_6).trans (by with_unfolding_all rfl)

theorem derivative_1164_6 : e1164.diff ⟨6, by decide⟩ = e13997 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_6) (congrArg (Expr.smartMul e1163) derivative_66_6)).trans (by with_unfolding_all rfl)

theorem derivative_1165_6 : e1165.diff ⟨6, by decide⟩ = e13998 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_6) (congrArg (Expr.smartMul e1157) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1166_6 : e1166.diff ⟨6, by decide⟩ = e13999 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_6) (congrArg (Expr.smartMul e1153) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1167_6 : e1167.diff ⟨6, by decide⟩ = e14000 := (congrArg Expr.smartNeg derivative_1166_6).trans (by with_unfolding_all rfl)

theorem derivative_1168_6 : e1168.diff ⟨6, by decide⟩ = e14001 := (congrArg₂ Expr.smartAdd derivative_1165_6 derivative_1167_6).trans (by with_unfolding_all rfl)

theorem derivative_1169_6 : e1169.diff ⟨6, by decide⟩ = e14004 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_6) (congrArg (Expr.smartMul e1168) derivative_52_6)).trans (by with_unfolding_all rfl)

theorem derivative_1170_6 : e1170.diff ⟨6, by decide⟩ = e14005 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_6) (congrArg (Expr.smartMul e1153) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1171_6 : e1171.diff ⟨6, by decide⟩ = e14006 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_6) (congrArg (Expr.smartMul e1157) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1172_6 : e1172.diff ⟨6, by decide⟩ = e14007 := (congrArg₂ Expr.smartAdd derivative_1170_6 derivative_1171_6).trans (by with_unfolding_all rfl)

theorem derivative_1173_6 : e1173.diff ⟨6, by decide⟩ = e14010 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_6) (congrArg (Expr.smartMul e1172) derivative_45_6)).trans (by with_unfolding_all rfl)

theorem derivative_1174_6 : e1174.diff ⟨6, by decide⟩ = e14011 := (congrArg₂ Expr.smartAdd derivative_1173_6 derivative_1173_6).trans (by with_unfolding_all rfl)

theorem derivative_1175_6 : e1175.diff ⟨6, by decide⟩ = e14012 := (congrArg Expr.smartNeg derivative_1174_6).trans (by with_unfolding_all rfl)

theorem derivative_1176_6 : e1176.diff ⟨6, by decide⟩ = e14015 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_6) (congrArg (Expr.smartMul e1175) derivative_213_6)).trans (by with_unfolding_all rfl)

theorem derivative_1177_6 : e1177.diff ⟨6, by decide⟩ = e14018 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_6) (congrArg (Expr.smartMul e1176) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1178_6 : e1178.diff ⟨6, by decide⟩ = e14021 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_6) (congrArg (Expr.smartMul e1172) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1179_6 : e1179.diff ⟨6, by decide⟩ = e14022 := (congrArg₂ Expr.smartAdd derivative_1177_6 derivative_1178_6).trans (by with_unfolding_all rfl)

theorem derivative_1180_6 : e1180.diff ⟨6, by decide⟩ = e14025 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_6) (congrArg (Expr.smartMul e1179) derivative_56_6)).trans (by with_unfolding_all rfl)

theorem derivative_1181_6 : e1181.diff ⟨6, by decide⟩ = e14026 := (congrArg₂ Expr.smartAdd derivative_1169_6 derivative_1180_6).trans (by with_unfolding_all rfl)

theorem derivative_1182_6 : e1182.diff ⟨6, by decide⟩ = e14029 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_6) (congrArg (Expr.smartMul e1181) derivative_207_6)).trans (by with_unfolding_all rfl)

theorem derivative_1183_6 : e1183.diff ⟨6, by decide⟩ = e14032 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_6) (congrArg (Expr.smartMul e1182) derivative_63_6)).trans (by with_unfolding_all rfl)

theorem derivative_1184_6 : e1184.diff ⟨6, by decide⟩ = e14033 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_6) (congrArg (Expr.smartMul e1176) derivative_38_6)).trans (by with_unfolding_all rfl)

theorem derivative_1185_6 : e1185.diff ⟨6, by decide⟩ = e14034 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_6) (congrArg (Expr.smartMul e1157) derivative_49_6)).trans (by with_unfolding_all rfl)

theorem derivative_1186_6 : e1186.diff ⟨6, by decide⟩ = e14035 := (congrArg₂ Expr.smartAdd derivative_1184_6 derivative_1185_6).trans (by with_unfolding_all rfl)

theorem derivative_1187_6 : e1187.diff ⟨6, by decide⟩ = e14038 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_6) (congrArg (Expr.smartMul e1186) derivative_65_6)).trans (by with_unfolding_all rfl)

theorem derivative_1188_6 : e1188.diff ⟨6, by decide⟩ = e14039 := (congrArg₂ Expr.smartAdd derivative_1183_6 derivative_1187_6).trans (by with_unfolding_all rfl)

theorem derivative_1189_6 : e1189.diff ⟨6, by decide⟩ = e14040 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_6) (congrArg (Expr.smartMul e1188) derivative_71_6)).trans (by with_unfolding_all rfl)

theorem derivative_1190_6 : e1190.diff ⟨6, by decide⟩ = e14041 := (congrArg₂ Expr.smartAdd derivative_1164_6 derivative_1189_6).trans (by with_unfolding_all rfl)

theorem derivative_1191_6 : e1191.diff ⟨6, by decide⟩ = e14044 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_6) (congrArg (Expr.smartMul e1179) derivative_216_6)).trans (by with_unfolding_all rfl)

theorem derivative_1192_6 : e1192.diff ⟨6, by decide⟩ = e14047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_6) (congrArg (Expr.smartMul e1191) derivative_60_6)).trans (by with_unfolding_all rfl)

theorem derivative_1193_6 : e1193.diff ⟨6, by decide⟩ = e14050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_6) (congrArg (Expr.smartMul e1172) derivative_42_6)).trans (by with_unfolding_all rfl)

theorem derivative_1194_6 : e1194.diff ⟨6, by decide⟩ = e14053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_6) (congrArg (Expr.smartMul e1176) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_1195_6 : e1195.diff ⟨6, by decide⟩ = e14054 := (congrArg Expr.smartNeg derivative_1194_6).trans (by with_unfolding_all rfl)

theorem derivative_1196_6 : e1196.diff ⟨6, by decide⟩ = e14055 := (congrArg₂ Expr.smartAdd derivative_1193_6 derivative_1195_6).trans (by with_unfolding_all rfl)

theorem derivative_1197_6 : e1197.diff ⟨6, by decide⟩ = e14058 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_6) (congrArg (Expr.smartMul e1196) derivative_61_6)).trans (by with_unfolding_all rfl)

theorem derivative_1198_6 : e1198.diff ⟨6, by decide⟩ = e14059 := (congrArg₂ Expr.smartAdd derivative_1192_6 derivative_1197_6).trans (by with_unfolding_all rfl)

theorem derivative_1199_6 : e1199.diff ⟨6, by decide⟩ = e14060 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_6) (congrArg (Expr.smartMul e1198) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_1200_6 : e1200.diff ⟨6, by decide⟩ = e14061 := (congrArg₂ Expr.smartAdd derivative_1190_6 derivative_1199_6).trans (by with_unfolding_all rfl)

theorem derivative_1201_6 : e1201.diff ⟨6, by decide⟩ = e14064 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_6) (congrArg (Expr.smartMul e1198) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_1202_6 : e1202.diff ⟨6, by decide⟩ = e14065 := (congrArg₂ Expr.smartAdd derivative_1201_6 derivative_1201_6).trans (by with_unfolding_all rfl)

theorem derivative_1203_6 : e1203.diff ⟨6, by decide⟩ = e14068 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_6) (congrArg (Expr.smartMul e1202) derivative_226_6)).trans (by with_unfolding_all rfl)

theorem derivative_1204_6 : e1204.diff ⟨6, by decide⟩ = e14071 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_6) (congrArg (Expr.smartMul e1203) derivative_224_6)).trans (by with_unfolding_all rfl)

theorem derivative_1205_6 : e1205.diff ⟨6, by decide⟩ = e14074 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_6) (congrArg (Expr.smartMul e1204) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_1206_6 : e1206.diff ⟨6, by decide⟩ = e14077 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_6) (congrArg (Expr.smartMul e1198) derivative_90_6)).trans (by with_unfolding_all rfl)

theorem derivative_1207_6 : e1207.diff ⟨6, by decide⟩ = e14078 := (congrArg₂ Expr.smartAdd derivative_1205_6 derivative_1206_6).trans (by with_unfolding_all rfl)

theorem derivative_1208_6 : e1208.diff ⟨6, by decide⟩ = e14081 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_6) (congrArg (Expr.smartMul e1207) derivative_91_6)).trans (by with_unfolding_all rfl)

theorem derivative_1209_6 : e1209.diff ⟨6, by decide⟩ = e14082 := (congrArg₂ Expr.smartAdd derivative_1208_6 derivative_1208_6).trans (by with_unfolding_all rfl)

theorem derivative_1210_6 : e1210.diff ⟨6, by decide⟩ = e14083 := (congrArg Expr.smartNeg derivative_1209_6).trans (by with_unfolding_all rfl)

theorem derivative_1211_6 : e1211.diff ⟨6, by decide⟩ = e14086 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_6) (congrArg (Expr.smartMul e1210) derivative_221_6)).trans (by with_unfolding_all rfl)

theorem derivative_1212_6 : e1212.diff ⟨6, by decide⟩ = e14089 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_6) (congrArg (Expr.smartMul e1211) derivative_219_6)).trans (by with_unfolding_all rfl)

theorem derivative_1213_6 : e1213.diff ⟨6, by decide⟩ = e14092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_6) (congrArg (Expr.smartMul e1212) derivative_126_6)).trans (by with_unfolding_all rfl)

theorem derivative_1214_6 : e1214.diff ⟨6, by decide⟩ = e14093 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_6) (congrArg (Expr.smartMul e1207) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1215_6 : e1215.diff ⟨6, by decide⟩ = e14096 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_6) (congrArg (Expr.smartMul e1214) derivative_127_6)).trans (by with_unfolding_all rfl)

theorem derivative_1216_6 : e1216.diff ⟨6, by decide⟩ = e14097 := (congrArg₂ Expr.smartAdd derivative_1213_6 derivative_1215_6).trans (by with_unfolding_all rfl)

theorem derivative_1217_6 : e1217.diff ⟨6, by decide⟩ = e14098 := (congrArg₂ Expr.smartAdd derivative_1200_6 derivative_1216_6).trans (by with_unfolding_all rfl)

theorem derivative_1218_6 : e1218.diff ⟨6, by decide⟩ = e14101 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_6) (congrArg (Expr.smartMul e1217) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1219_6 : e1219.diff ⟨6, by decide⟩ = e14102 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_6) (congrArg (Expr.smartMul e1211) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1220_6 : e1220.diff ⟨6, by decide⟩ = e14103 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_6) (congrArg (Expr.smartMul e1207) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1221_6 : e1221.diff ⟨6, by decide⟩ = e14104 := (congrArg Expr.smartNeg derivative_1220_6).trans (by with_unfolding_all rfl)

theorem derivative_1222_6 : e1222.diff ⟨6, by decide⟩ = e14105 := (congrArg₂ Expr.smartAdd derivative_1219_6 derivative_1221_6).trans (by with_unfolding_all rfl)

theorem derivative_1223_6 : e1223.diff ⟨6, by decide⟩ = e14108 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_6) (congrArg (Expr.smartMul e1222) derivative_111_6)).trans (by with_unfolding_all rfl)

theorem derivative_1224_6 : e1224.diff ⟨6, by decide⟩ = e14109 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_6) (congrArg (Expr.smartMul e1207) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1225_6 : e1225.diff ⟨6, by decide⟩ = e14110 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_6) (congrArg (Expr.smartMul e1211) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1226_6 : e1226.diff ⟨6, by decide⟩ = e14111 := (congrArg₂ Expr.smartAdd derivative_1224_6 derivative_1225_6).trans (by with_unfolding_all rfl)

theorem derivative_1227_6 : e1227.diff ⟨6, by decide⟩ = e14114 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_6) (congrArg (Expr.smartMul e1226) derivative_104_6)).trans (by with_unfolding_all rfl)

theorem derivative_1228_6 : e1228.diff ⟨6, by decide⟩ = e14115 := (congrArg₂ Expr.smartAdd derivative_1227_6 derivative_1227_6).trans (by with_unfolding_all rfl)

theorem derivative_1229_6 : e1229.diff ⟨6, by decide⟩ = e14116 := (congrArg Expr.smartNeg derivative_1228_6).trans (by with_unfolding_all rfl)

theorem derivative_1230_6 : e1230.diff ⟨6, by decide⟩ = e14119 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_6) (congrArg (Expr.smartMul e1229) derivative_235_6)).trans (by with_unfolding_all rfl)

theorem derivative_1231_6 : e1231.diff ⟨6, by decide⟩ = e14120 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_6) (congrArg (Expr.smartMul e1230) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1232_6 : e1232.diff ⟨6, by decide⟩ = e14121 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_6) (congrArg (Expr.smartMul e1226) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1233_6 : e1233.diff ⟨6, by decide⟩ = e14122 := (congrArg₂ Expr.smartAdd derivative_1231_6 derivative_1232_6).trans (by with_unfolding_all rfl)

theorem derivative_1234_6 : e1234.diff ⟨6, by decide⟩ = e14125 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_6) (congrArg (Expr.smartMul e1233) derivative_115_6)).trans (by with_unfolding_all rfl)

theorem derivative_1235_6 : e1235.diff ⟨6, by decide⟩ = e14126 := (congrArg₂ Expr.smartAdd derivative_1223_6 derivative_1234_6).trans (by with_unfolding_all rfl)

theorem derivative_1236_6 : e1236.diff ⟨6, by decide⟩ = e14129 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_6) (congrArg (Expr.smartMul e1235) derivative_229_6)).trans (by with_unfolding_all rfl)

theorem derivative_1237_6 : e1237.diff ⟨6, by decide⟩ = e14132 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_6) (congrArg (Expr.smartMul e1236) derivative_122_6)).trans (by with_unfolding_all rfl)

theorem derivative_1238_6 : e1238.diff ⟨6, by decide⟩ = e14135 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_6) (congrArg (Expr.smartMul e1230) derivative_97_6)).trans (by with_unfolding_all rfl)

theorem derivative_1239_6 : e1239.diff ⟨6, by decide⟩ = e14138 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_6) (congrArg (Expr.smartMul e1211) derivative_108_6)).trans (by with_unfolding_all rfl)

theorem derivative_1240_6 : e1240.diff ⟨6, by decide⟩ = e14139 := (congrArg₂ Expr.smartAdd derivative_1238_6 derivative_1239_6).trans (by with_unfolding_all rfl)

theorem derivative_1241_6 : e1241.diff ⟨6, by decide⟩ = e14142 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_6) (congrArg (Expr.smartMul e1240) derivative_124_6)).trans (by with_unfolding_all rfl)

theorem derivative_1242_6 : e1242.diff ⟨6, by decide⟩ = e14143 := (congrArg₂ Expr.smartAdd derivative_1237_6 derivative_1241_6).trans (by with_unfolding_all rfl)

theorem derivative_1243_6 : e1243.diff ⟨6, by decide⟩ = e14146 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_6) (congrArg (Expr.smartMul e1242) derivative_129_6)).trans (by with_unfolding_all rfl)

theorem derivative_1244_6 : e1244.diff ⟨6, by decide⟩ = e14147 := (congrArg₂ Expr.smartAdd derivative_1218_6 derivative_1243_6).trans (by with_unfolding_all rfl)

theorem derivative_1245_6 : e1245.diff ⟨6, by decide⟩ = e14150 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_6) (congrArg (Expr.smartMul e1233) derivative_238_6)).trans (by with_unfolding_all rfl)

theorem derivative_1246_6 : e1246.diff ⟨6, by decide⟩ = e14153 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_6) (congrArg (Expr.smartMul e1245) derivative_119_6)).trans (by with_unfolding_all rfl)

theorem derivative_1247_6 : e1247.diff ⟨6, by decide⟩ = e14154 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_6) (congrArg (Expr.smartMul e1226) derivative_101_6)).trans (by with_unfolding_all rfl)

theorem derivative_1248_6 : e1248.diff ⟨6, by decide⟩ = e14155 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_6) (congrArg (Expr.smartMul e1230) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_1249_6 : e1249.diff ⟨6, by decide⟩ = e14156 := (congrArg Expr.smartNeg derivative_1248_6).trans (by with_unfolding_all rfl)

theorem derivative_1250_6 : e1250.diff ⟨6, by decide⟩ = e14157 := (congrArg₂ Expr.smartAdd derivative_1247_6 derivative_1249_6).trans (by with_unfolding_all rfl)

theorem derivative_1251_6 : e1251.diff ⟨6, by decide⟩ = e14160 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_6) (congrArg (Expr.smartMul e1250) derivative_120_6)).trans (by with_unfolding_all rfl)

theorem derivative_1252_6 : e1252.diff ⟨6, by decide⟩ = e14161 := (congrArg₂ Expr.smartAdd derivative_1246_6 derivative_1251_6).trans (by with_unfolding_all rfl)

theorem derivative_1253_6 : e1253.diff ⟨6, by decide⟩ = e14162 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_6) (congrArg (Expr.smartMul e1252) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_1254_6 : e1254.diff ⟨6, by decide⟩ = e14163 := (congrArg₂ Expr.smartAdd derivative_1244_6 derivative_1253_6).trans (by with_unfolding_all rfl)

theorem derivative_1255_6 : e1255.diff ⟨6, by decide⟩ = e14166 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_6) (congrArg (Expr.smartMul e1252) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_1256_6 : e1256.diff ⟨6, by decide⟩ = e14167 := (congrArg₂ Expr.smartAdd derivative_1255_6 derivative_1255_6).trans (by with_unfolding_all rfl)

theorem derivative_1257_6 : e1257.diff ⟨6, by decide⟩ = e14170 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_6) (congrArg (Expr.smartMul e1256) derivative_248_6)).trans (by with_unfolding_all rfl)

theorem derivative_1258_6 : e1258.diff ⟨6, by decide⟩ = e14173 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_6) (congrArg (Expr.smartMul e1257) derivative_246_6)).trans (by with_unfolding_all rfl)

theorem derivative_1259_6 : e1259.diff ⟨6, by decide⟩ = e14176 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_6) (congrArg (Expr.smartMul e1258) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_1260_6 : e1260.diff ⟨6, by decide⟩ = e14179 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_6) (congrArg (Expr.smartMul e1252) derivative_147_6)).trans (by with_unfolding_all rfl)

theorem derivative_1261_6 : e1261.diff ⟨6, by decide⟩ = e14180 := (congrArg₂ Expr.smartAdd derivative_1259_6 derivative_1260_6).trans (by with_unfolding_all rfl)

theorem derivative_1262_6 : e1262.diff ⟨6, by decide⟩ = e14183 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_6) (congrArg (Expr.smartMul e1261) derivative_148_6)).trans (by with_unfolding_all rfl)

theorem derivative_1263_6 : e1263.diff ⟨6, by decide⟩ = e14184 := (congrArg₂ Expr.smartAdd derivative_1262_6 derivative_1262_6).trans (by with_unfolding_all rfl)

theorem derivative_1264_6 : e1264.diff ⟨6, by decide⟩ = e14185 := (congrArg Expr.smartNeg derivative_1263_6).trans (by with_unfolding_all rfl)

theorem derivative_1265_6 : e1265.diff ⟨6, by decide⟩ = e14188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_6) (congrArg (Expr.smartMul e1264) derivative_243_6)).trans (by with_unfolding_all rfl)

theorem derivative_1266_6 : e1266.diff ⟨6, by decide⟩ = e14191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_6) (congrArg (Expr.smartMul e1265) derivative_241_6)).trans (by with_unfolding_all rfl)

theorem derivative_1267_6 : e1267.diff ⟨6, by decide⟩ = e14194 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_6) (congrArg (Expr.smartMul e1266) derivative_183_6)).trans (by with_unfolding_all rfl)

theorem derivative_1268_6 : e1268.diff ⟨6, by decide⟩ = e14195 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_6) (congrArg (Expr.smartMul e1261) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_1269_6 : e1269.diff ⟨6, by decide⟩ = e14198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_6) (congrArg (Expr.smartMul e1268) derivative_184_6)).trans (by with_unfolding_all rfl)

theorem derivative_1270_6 : e1270.diff ⟨6, by decide⟩ = e14199 := (congrArg₂ Expr.smartAdd derivative_1267_6 derivative_1269_6).trans (by with_unfolding_all rfl)

theorem derivative_1271_6 : e1271.diff ⟨6, by decide⟩ = e14200 := (congrArg₂ Expr.smartAdd derivative_1254_6 derivative_1270_6).trans (by with_unfolding_all rfl)

theorem derivative_1272_6 : e1272.diff ⟨6, by decide⟩ = e14203 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_6) (congrArg (Expr.smartMul e1271) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1273_6 : e1273.diff ⟨6, by decide⟩ = e14204 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_6) (congrArg (Expr.smartMul e1265) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1274_6 : e1274.diff ⟨6, by decide⟩ = e14205 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_6) (congrArg (Expr.smartMul e1261) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1275_6 : e1275.diff ⟨6, by decide⟩ = e14206 := (congrArg Expr.smartNeg derivative_1274_6).trans (by with_unfolding_all rfl)

theorem derivative_1276_6 : e1276.diff ⟨6, by decide⟩ = e14207 := (congrArg₂ Expr.smartAdd derivative_1273_6 derivative_1275_6).trans (by with_unfolding_all rfl)

theorem derivative_1277_6 : e1277.diff ⟨6, by decide⟩ = e14210 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_6) (congrArg (Expr.smartMul e1276) derivative_168_6)).trans (by with_unfolding_all rfl)

theorem derivative_1278_6 : e1278.diff ⟨6, by decide⟩ = e14211 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_6) (congrArg (Expr.smartMul e1261) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1279_6 : e1279.diff ⟨6, by decide⟩ = e14212 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_6) (congrArg (Expr.smartMul e1265) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1280_6 : e1280.diff ⟨6, by decide⟩ = e14213 := (congrArg₂ Expr.smartAdd derivative_1278_6 derivative_1279_6).trans (by with_unfolding_all rfl)

theorem derivative_1281_6 : e1281.diff ⟨6, by decide⟩ = e14216 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_6) (congrArg (Expr.smartMul e1280) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_1282_6 : e1282.diff ⟨6, by decide⟩ = e14217 := (congrArg₂ Expr.smartAdd derivative_1281_6 derivative_1281_6).trans (by with_unfolding_all rfl)

theorem derivative_1283_6 : e1283.diff ⟨6, by decide⟩ = e14218 := (congrArg Expr.smartNeg derivative_1282_6).trans (by with_unfolding_all rfl)

theorem derivative_1284_6 : e1284.diff ⟨6, by decide⟩ = e14221 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_6) (congrArg (Expr.smartMul e1283) derivative_257_6)).trans (by with_unfolding_all rfl)

theorem derivative_1285_6 : e1285.diff ⟨6, by decide⟩ = e14222 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_6) (congrArg (Expr.smartMul e1284) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1286_6 : e1286.diff ⟨6, by decide⟩ = e14223 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_6) (congrArg (Expr.smartMul e1280) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1287_6 : e1287.diff ⟨6, by decide⟩ = e14224 := (congrArg₂ Expr.smartAdd derivative_1285_6 derivative_1286_6).trans (by with_unfolding_all rfl)

theorem derivative_1288_6 : e1288.diff ⟨6, by decide⟩ = e14227 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_6) (congrArg (Expr.smartMul e1287) derivative_172_6)).trans (by with_unfolding_all rfl)

theorem derivative_1289_6 : e1289.diff ⟨6, by decide⟩ = e14228 := (congrArg₂ Expr.smartAdd derivative_1277_6 derivative_1288_6).trans (by with_unfolding_all rfl)

theorem derivative_1290_6 : e1290.diff ⟨6, by decide⟩ = e14231 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_6) (congrArg (Expr.smartMul e1289) derivative_251_6)).trans (by with_unfolding_all rfl)

theorem derivative_1291_6 : e1291.diff ⟨6, by decide⟩ = e14234 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_6) (congrArg (Expr.smartMul e1290) derivative_179_6)).trans (by with_unfolding_all rfl)

theorem derivative_1292_6 : e1292.diff ⟨6, by decide⟩ = e14237 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_6) (congrArg (Expr.smartMul e1284) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_1293_6 : e1293.diff ⟨6, by decide⟩ = e14240 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_6) (congrArg (Expr.smartMul e1265) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_1294_6 : e1294.diff ⟨6, by decide⟩ = e14241 := (congrArg₂ Expr.smartAdd derivative_1292_6 derivative_1293_6).trans (by with_unfolding_all rfl)

theorem derivative_1295_6 : e1295.diff ⟨6, by decide⟩ = e14244 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_6) (congrArg (Expr.smartMul e1294) derivative_181_6)).trans (by with_unfolding_all rfl)

theorem derivative_1296_6 : e1296.diff ⟨6, by decide⟩ = e14245 := (congrArg₂ Expr.smartAdd derivative_1291_6 derivative_1295_6).trans (by with_unfolding_all rfl)

theorem derivative_1297_6 : e1297.diff ⟨6, by decide⟩ = e14248 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_6) (congrArg (Expr.smartMul e1296) derivative_186_6)).trans (by with_unfolding_all rfl)

theorem derivative_1298_6 : e1298.diff ⟨6, by decide⟩ = e14249 := (congrArg₂ Expr.smartAdd derivative_1272_6 derivative_1297_6).trans (by with_unfolding_all rfl)

theorem derivative_1299_6 : e1299.diff ⟨6, by decide⟩ = e14252 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_6) (congrArg (Expr.smartMul e1287) derivative_260_6)).trans (by with_unfolding_all rfl)

theorem derivative_1300_6 : e1300.diff ⟨6, by decide⟩ = e14255 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_6) (congrArg (Expr.smartMul e1299) derivative_176_6)).trans (by with_unfolding_all rfl)

theorem derivative_1301_6 : e1301.diff ⟨6, by decide⟩ = e14256 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_6) (congrArg (Expr.smartMul e1280) derivative_158_6)).trans (by with_unfolding_all rfl)

theorem derivative_1302_6 : e1302.diff ⟨6, by decide⟩ = e14257 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_6) (congrArg (Expr.smartMul e1284) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_1303_6 : e1303.diff ⟨6, by decide⟩ = e14258 := (congrArg Expr.smartNeg derivative_1302_6).trans (by with_unfolding_all rfl)

theorem derivative_1304_6 : e1304.diff ⟨6, by decide⟩ = e14259 := (congrArg₂ Expr.smartAdd derivative_1301_6 derivative_1303_6).trans (by with_unfolding_all rfl)

theorem derivative_1305_6 : e1305.diff ⟨6, by decide⟩ = e14262 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_6) (congrArg (Expr.smartMul e1304) derivative_177_6)).trans (by with_unfolding_all rfl)

theorem derivative_1306_6 : e1306.diff ⟨6, by decide⟩ = e14263 := (congrArg₂ Expr.smartAdd derivative_1300_6 derivative_1305_6).trans (by with_unfolding_all rfl)

theorem derivative_1307_6 : e1307.diff ⟨6, by decide⟩ = e14264 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_6) (congrArg (Expr.smartMul e1306) derivative_188_6)).trans (by with_unfolding_all rfl)

theorem derivative_1308_6 : e1308.diff ⟨6, by decide⟩ = e14265 := (congrArg₂ Expr.smartAdd derivative_1298_6 derivative_1307_6).trans (by with_unfolding_all rfl)

theorem derivative_194_7 : e194.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_7).trans (by with_unfolding_all rfl)

theorem derivative_1140_7 : e1140.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_7) (congrArg (Expr.smartMul e2) derivative_194_7)).trans (by with_unfolding_all rfl)

theorem derivative_191_7 : e191.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_7) (congrArg (Expr.smartMul e6) derivative_6_7)).trans (by with_unfolding_all rfl)

theorem derivative_192_7 : e192.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_7).trans (by with_unfolding_all rfl)

theorem derivative_193_7 : e193.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_7).trans (by with_unfolding_all rfl)

theorem derivative_1141_7 : e1141.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_7) (congrArg (Expr.smartMul e1140) derivative_193_7)).trans (by with_unfolding_all rfl)

theorem derivative_1142_7 : e1142.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_7) (congrArg (Expr.smartMul e1141) derivative_5_7)).trans (by with_unfolding_all rfl)

theorem derivative_1143_7 : e1143.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_7) (congrArg (Expr.smartMul e2) derivative_6_7)).trans (by with_unfolding_all rfl)

theorem derivative_1144_7 : e1144.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_7) (congrArg (Expr.smartMul e1143) derivative_7_7)).trans (by with_unfolding_all rfl)

theorem derivative_1145_7 : e1145.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_7 derivative_1144_7).trans (by with_unfolding_all rfl)

theorem derivative_1146_7 : e1146.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_7) (congrArg (Expr.smartMul e1145) derivative_10_7)).trans (by with_unfolding_all rfl)

theorem derivative_1147_7 : e1147.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_7) (congrArg (Expr.smartMul e1145) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_1148_7 : e1148.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_7 derivative_1147_7).trans (by with_unfolding_all rfl)

theorem derivative_203_7 : e203.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_7) (congrArg (Expr.smartMul e30) derivative_13_7)).trans (by with_unfolding_all rfl)

theorem derivative_204_7 : e204.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_7).trans (by with_unfolding_all rfl)

theorem derivative_1149_7 : e1149.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_7) (congrArg (Expr.smartMul e1148) derivative_204_7)).trans (by with_unfolding_all rfl)

theorem derivative_200_7 : e200.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_7) (congrArg (Expr.smartMul e30) derivative_30_7)).trans (by with_unfolding_all rfl)

theorem derivative_201_7 : e201.diff ⟨7, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_7).trans (by with_unfolding_all rfl)

theorem derivative_202_7 : e202.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_7).trans (by with_unfolding_all rfl)

theorem derivative_1150_7 : e1150.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_7) (congrArg (Expr.smartMul e1149) derivative_202_7)).trans (by with_unfolding_all rfl)

theorem derivative_1151_7 : e1151.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_7) (congrArg (Expr.smartMul e1150) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_1152_7 : e1152.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_7) (congrArg (Expr.smartMul e1145) derivative_31_7)).trans (by with_unfolding_all rfl)

theorem derivative_1153_7 : e1153.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_7 derivative_1152_7).trans (by with_unfolding_all rfl)

theorem derivative_1154_7 : e1154.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_7) (congrArg (Expr.smartMul e1153) derivative_32_7)).trans (by with_unfolding_all rfl)

theorem derivative_1155_7 : e1155.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_7 derivative_1154_7).trans (by with_unfolding_all rfl)

theorem derivative_1156_7 : e1156.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_7).trans (by with_unfolding_all rfl)

theorem derivative_1157_7 : e1157.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_7) (congrArg (Expr.smartMul e1156) derivative_199_7)).trans (by with_unfolding_all rfl)

theorem derivative_1158_7 : e1158.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_7) (congrArg (Expr.smartMul e1157) derivative_197_7)).trans (by with_unfolding_all rfl)

theorem derivative_1159_7 : e1159.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_7) (congrArg (Expr.smartMul e1158) derivative_68_7)).trans (by with_unfolding_all rfl)

theorem derivative_1160_7 : e1160.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_7) (congrArg (Expr.smartMul e1153) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1161_7 : e1161.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_7) (congrArg (Expr.smartMul e1160) derivative_69_7)).trans (by with_unfolding_all rfl)

theorem derivative_1162_7 : e1162.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_7 derivative_1161_7).trans (by with_unfolding_all rfl)

theorem derivative_1163_7 : e1163.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_7 derivative_1162_7).trans (by with_unfolding_all rfl)

theorem derivative_1164_7 : e1164.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_7) (congrArg (Expr.smartMul e1163) derivative_66_7)).trans (by with_unfolding_all rfl)

theorem derivative_1165_7 : e1165.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_7) (congrArg (Expr.smartMul e1157) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1166_7 : e1166.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_7) (congrArg (Expr.smartMul e1153) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1167_7 : e1167.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_7).trans (by with_unfolding_all rfl)

theorem derivative_1168_7 : e1168.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_7 derivative_1167_7).trans (by with_unfolding_all rfl)

theorem derivative_1169_7 : e1169.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_7) (congrArg (Expr.smartMul e1168) derivative_52_7)).trans (by with_unfolding_all rfl)

theorem derivative_1170_7 : e1170.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_7) (congrArg (Expr.smartMul e1153) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1171_7 : e1171.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_7) (congrArg (Expr.smartMul e1157) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1172_7 : e1172.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_7 derivative_1171_7).trans (by with_unfolding_all rfl)

theorem derivative_1173_7 : e1173.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_7) (congrArg (Expr.smartMul e1172) derivative_45_7)).trans (by with_unfolding_all rfl)

theorem derivative_1174_7 : e1174.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_7 derivative_1173_7).trans (by with_unfolding_all rfl)

theorem derivative_1175_7 : e1175.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_7).trans (by with_unfolding_all rfl)

theorem derivative_1176_7 : e1176.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_7) (congrArg (Expr.smartMul e1175) derivative_213_7)).trans (by with_unfolding_all rfl)

theorem derivative_1177_7 : e1177.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_7) (congrArg (Expr.smartMul e1176) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1178_7 : e1178.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_7) (congrArg (Expr.smartMul e1172) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1179_7 : e1179.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_7 derivative_1178_7).trans (by with_unfolding_all rfl)

theorem derivative_1180_7 : e1180.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_7) (congrArg (Expr.smartMul e1179) derivative_56_7)).trans (by with_unfolding_all rfl)

theorem derivative_1181_7 : e1181.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_7 derivative_1180_7).trans (by with_unfolding_all rfl)

theorem derivative_1182_7 : e1182.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_7) (congrArg (Expr.smartMul e1181) derivative_207_7)).trans (by with_unfolding_all rfl)

theorem derivative_1183_7 : e1183.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_7) (congrArg (Expr.smartMul e1182) derivative_63_7)).trans (by with_unfolding_all rfl)

theorem derivative_1184_7 : e1184.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_7) (congrArg (Expr.smartMul e1176) derivative_38_7)).trans (by with_unfolding_all rfl)

theorem derivative_1185_7 : e1185.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_7) (congrArg (Expr.smartMul e1157) derivative_49_7)).trans (by with_unfolding_all rfl)

theorem derivative_1186_7 : e1186.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_7 derivative_1185_7).trans (by with_unfolding_all rfl)

theorem derivative_1187_7 : e1187.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_7) (congrArg (Expr.smartMul e1186) derivative_65_7)).trans (by with_unfolding_all rfl)

theorem derivative_1188_7 : e1188.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_7 derivative_1187_7).trans (by with_unfolding_all rfl)

theorem derivative_1189_7 : e1189.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_7) (congrArg (Expr.smartMul e1188) derivative_71_7)).trans (by with_unfolding_all rfl)

theorem derivative_1190_7 : e1190.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_7 derivative_1189_7).trans (by with_unfolding_all rfl)

theorem derivative_1191_7 : e1191.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_7) (congrArg (Expr.smartMul e1179) derivative_216_7)).trans (by with_unfolding_all rfl)

theorem derivative_1192_7 : e1192.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_7) (congrArg (Expr.smartMul e1191) derivative_60_7)).trans (by with_unfolding_all rfl)

theorem derivative_1193_7 : e1193.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_7) (congrArg (Expr.smartMul e1172) derivative_42_7)).trans (by with_unfolding_all rfl)

theorem derivative_1194_7 : e1194.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_7) (congrArg (Expr.smartMul e1176) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_1195_7 : e1195.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_7).trans (by with_unfolding_all rfl)

theorem derivative_1196_7 : e1196.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_7 derivative_1195_7).trans (by with_unfolding_all rfl)

theorem derivative_1197_7 : e1197.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_7) (congrArg (Expr.smartMul e1196) derivative_61_7)).trans (by with_unfolding_all rfl)

theorem derivative_1198_7 : e1198.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_7 derivative_1197_7).trans (by with_unfolding_all rfl)

theorem derivative_1199_7 : e1199.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_7) (congrArg (Expr.smartMul e1198) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_1200_7 : e1200.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_7 derivative_1199_7).trans (by with_unfolding_all rfl)

theorem derivative_1201_7 : e1201.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_7) (congrArg (Expr.smartMul e1198) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_1202_7 : e1202.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_7 derivative_1201_7).trans (by with_unfolding_all rfl)

theorem derivative_1203_7 : e1203.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_7) (congrArg (Expr.smartMul e1202) derivative_226_7)).trans (by with_unfolding_all rfl)

theorem derivative_1204_7 : e1204.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_7) (congrArg (Expr.smartMul e1203) derivative_224_7)).trans (by with_unfolding_all rfl)

theorem derivative_1205_7 : e1205.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_7) (congrArg (Expr.smartMul e1204) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_1206_7 : e1206.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_7) (congrArg (Expr.smartMul e1198) derivative_90_7)).trans (by with_unfolding_all rfl)

theorem derivative_1207_7 : e1207.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_7 derivative_1206_7).trans (by with_unfolding_all rfl)

theorem derivative_1208_7 : e1208.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_7) (congrArg (Expr.smartMul e1207) derivative_91_7)).trans (by with_unfolding_all rfl)

theorem derivative_1209_7 : e1209.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_7 derivative_1208_7).trans (by with_unfolding_all rfl)

theorem derivative_1210_7 : e1210.diff ⟨7, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_7).trans (by with_unfolding_all rfl)

theorem derivative_1211_7 : e1211.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_7) (congrArg (Expr.smartMul e1210) derivative_221_7)).trans (by with_unfolding_all rfl)

theorem derivative_1212_7 : e1212.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_7) (congrArg (Expr.smartMul e1211) derivative_219_7)).trans (by with_unfolding_all rfl)

theorem derivative_1213_7 : e1213.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_7) (congrArg (Expr.smartMul e1212) derivative_126_7)).trans (by with_unfolding_all rfl)

theorem derivative_1214_7 : e1214.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_7) (congrArg (Expr.smartMul e1207) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1215_7 : e1215.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_7) (congrArg (Expr.smartMul e1214) derivative_127_7)).trans (by with_unfolding_all rfl)

theorem derivative_1216_7 : e1216.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_7 derivative_1215_7).trans (by with_unfolding_all rfl)

theorem derivative_1217_7 : e1217.diff ⟨7, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_7 derivative_1216_7).trans (by with_unfolding_all rfl)

theorem derivative_1218_7 : e1218.diff ⟨7, by decide⟩ = e14266 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_7) (congrArg (Expr.smartMul e1217) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1219_7 : e1219.diff ⟨7, by decide⟩ = e14267 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_7) (congrArg (Expr.smartMul e1211) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1220_7 : e1220.diff ⟨7, by decide⟩ = e14268 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_7) (congrArg (Expr.smartMul e1207) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1221_7 : e1221.diff ⟨7, by decide⟩ = e14269 := (congrArg Expr.smartNeg derivative_1220_7).trans (by with_unfolding_all rfl)

theorem derivative_1222_7 : e1222.diff ⟨7, by decide⟩ = e14270 := (congrArg₂ Expr.smartAdd derivative_1219_7 derivative_1221_7).trans (by with_unfolding_all rfl)

theorem derivative_1223_7 : e1223.diff ⟨7, by decide⟩ = e14273 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_7) (congrArg (Expr.smartMul e1222) derivative_111_7)).trans (by with_unfolding_all rfl)

theorem derivative_1224_7 : e1224.diff ⟨7, by decide⟩ = e14274 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_7) (congrArg (Expr.smartMul e1207) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1225_7 : e1225.diff ⟨7, by decide⟩ = e14275 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_7) (congrArg (Expr.smartMul e1211) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1226_7 : e1226.diff ⟨7, by decide⟩ = e14276 := (congrArg₂ Expr.smartAdd derivative_1224_7 derivative_1225_7).trans (by with_unfolding_all rfl)

theorem derivative_1227_7 : e1227.diff ⟨7, by decide⟩ = e14279 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_7) (congrArg (Expr.smartMul e1226) derivative_104_7)).trans (by with_unfolding_all rfl)

theorem derivative_1228_7 : e1228.diff ⟨7, by decide⟩ = e14280 := (congrArg₂ Expr.smartAdd derivative_1227_7 derivative_1227_7).trans (by with_unfolding_all rfl)

theorem derivative_1229_7 : e1229.diff ⟨7, by decide⟩ = e14281 := (congrArg Expr.smartNeg derivative_1228_7).trans (by with_unfolding_all rfl)

theorem derivative_1230_7 : e1230.diff ⟨7, by decide⟩ = e14284 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_7) (congrArg (Expr.smartMul e1229) derivative_235_7)).trans (by with_unfolding_all rfl)

theorem derivative_1231_7 : e1231.diff ⟨7, by decide⟩ = e14287 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_7) (congrArg (Expr.smartMul e1230) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1232_7 : e1232.diff ⟨7, by decide⟩ = e14290 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_7) (congrArg (Expr.smartMul e1226) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1233_7 : e1233.diff ⟨7, by decide⟩ = e14291 := (congrArg₂ Expr.smartAdd derivative_1231_7 derivative_1232_7).trans (by with_unfolding_all rfl)

theorem derivative_1234_7 : e1234.diff ⟨7, by decide⟩ = e14294 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_7) (congrArg (Expr.smartMul e1233) derivative_115_7)).trans (by with_unfolding_all rfl)

theorem derivative_1235_7 : e1235.diff ⟨7, by decide⟩ = e14295 := (congrArg₂ Expr.smartAdd derivative_1223_7 derivative_1234_7).trans (by with_unfolding_all rfl)

theorem derivative_1236_7 : e1236.diff ⟨7, by decide⟩ = e14298 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_7) (congrArg (Expr.smartMul e1235) derivative_229_7)).trans (by with_unfolding_all rfl)

theorem derivative_1237_7 : e1237.diff ⟨7, by decide⟩ = e14301 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_7) (congrArg (Expr.smartMul e1236) derivative_122_7)).trans (by with_unfolding_all rfl)

theorem derivative_1238_7 : e1238.diff ⟨7, by decide⟩ = e14302 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_7) (congrArg (Expr.smartMul e1230) derivative_97_7)).trans (by with_unfolding_all rfl)

theorem derivative_1239_7 : e1239.diff ⟨7, by decide⟩ = e14303 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_7) (congrArg (Expr.smartMul e1211) derivative_108_7)).trans (by with_unfolding_all rfl)

theorem derivative_1240_7 : e1240.diff ⟨7, by decide⟩ = e14304 := (congrArg₂ Expr.smartAdd derivative_1238_7 derivative_1239_7).trans (by with_unfolding_all rfl)

theorem derivative_1241_7 : e1241.diff ⟨7, by decide⟩ = e14307 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_7) (congrArg (Expr.smartMul e1240) derivative_124_7)).trans (by with_unfolding_all rfl)

theorem derivative_1242_7 : e1242.diff ⟨7, by decide⟩ = e14308 := (congrArg₂ Expr.smartAdd derivative_1237_7 derivative_1241_7).trans (by with_unfolding_all rfl)

theorem derivative_1243_7 : e1243.diff ⟨7, by decide⟩ = e14309 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_7) (congrArg (Expr.smartMul e1242) derivative_129_7)).trans (by with_unfolding_all rfl)

theorem derivative_1244_7 : e1244.diff ⟨7, by decide⟩ = e14310 := (congrArg₂ Expr.smartAdd derivative_1218_7 derivative_1243_7).trans (by with_unfolding_all rfl)

theorem derivative_1245_7 : e1245.diff ⟨7, by decide⟩ = e14313 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_7) (congrArg (Expr.smartMul e1233) derivative_238_7)).trans (by with_unfolding_all rfl)

theorem derivative_1246_7 : e1246.diff ⟨7, by decide⟩ = e14316 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_7) (congrArg (Expr.smartMul e1245) derivative_119_7)).trans (by with_unfolding_all rfl)

theorem derivative_1247_7 : e1247.diff ⟨7, by decide⟩ = e14319 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_7) (congrArg (Expr.smartMul e1226) derivative_101_7)).trans (by with_unfolding_all rfl)

theorem derivative_1248_7 : e1248.diff ⟨7, by decide⟩ = e14322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_7) (congrArg (Expr.smartMul e1230) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_1249_7 : e1249.diff ⟨7, by decide⟩ = e14323 := (congrArg Expr.smartNeg derivative_1248_7).trans (by with_unfolding_all rfl)

theorem derivative_1250_7 : e1250.diff ⟨7, by decide⟩ = e14324 := (congrArg₂ Expr.smartAdd derivative_1247_7 derivative_1249_7).trans (by with_unfolding_all rfl)

theorem derivative_1251_7 : e1251.diff ⟨7, by decide⟩ = e14327 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_7) (congrArg (Expr.smartMul e1250) derivative_120_7)).trans (by with_unfolding_all rfl)

theorem derivative_1252_7 : e1252.diff ⟨7, by decide⟩ = e14328 := (congrArg₂ Expr.smartAdd derivative_1246_7 derivative_1251_7).trans (by with_unfolding_all rfl)

theorem derivative_1253_7 : e1253.diff ⟨7, by decide⟩ = e14329 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_7) (congrArg (Expr.smartMul e1252) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_1254_7 : e1254.diff ⟨7, by decide⟩ = e14330 := (congrArg₂ Expr.smartAdd derivative_1244_7 derivative_1253_7).trans (by with_unfolding_all rfl)

theorem derivative_1255_7 : e1255.diff ⟨7, by decide⟩ = e14333 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_7) (congrArg (Expr.smartMul e1252) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_1256_7 : e1256.diff ⟨7, by decide⟩ = e14334 := (congrArg₂ Expr.smartAdd derivative_1255_7 derivative_1255_7).trans (by with_unfolding_all rfl)

theorem derivative_1257_7 : e1257.diff ⟨7, by decide⟩ = e14337 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_7) (congrArg (Expr.smartMul e1256) derivative_248_7)).trans (by with_unfolding_all rfl)

theorem derivative_1258_7 : e1258.diff ⟨7, by decide⟩ = e14340 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_7) (congrArg (Expr.smartMul e1257) derivative_246_7)).trans (by with_unfolding_all rfl)

theorem derivative_1259_7 : e1259.diff ⟨7, by decide⟩ = e14343 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_7) (congrArg (Expr.smartMul e1258) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_1260_7 : e1260.diff ⟨7, by decide⟩ = e14346 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_7) (congrArg (Expr.smartMul e1252) derivative_147_7)).trans (by with_unfolding_all rfl)

theorem derivative_1261_7 : e1261.diff ⟨7, by decide⟩ = e14347 := (congrArg₂ Expr.smartAdd derivative_1259_7 derivative_1260_7).trans (by with_unfolding_all rfl)

theorem derivative_1262_7 : e1262.diff ⟨7, by decide⟩ = e14350 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_7) (congrArg (Expr.smartMul e1261) derivative_148_7)).trans (by with_unfolding_all rfl)

theorem derivative_1263_7 : e1263.diff ⟨7, by decide⟩ = e14351 := (congrArg₂ Expr.smartAdd derivative_1262_7 derivative_1262_7).trans (by with_unfolding_all rfl)

theorem derivative_1264_7 : e1264.diff ⟨7, by decide⟩ = e14352 := (congrArg Expr.smartNeg derivative_1263_7).trans (by with_unfolding_all rfl)

theorem derivative_1265_7 : e1265.diff ⟨7, by decide⟩ = e14355 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_7) (congrArg (Expr.smartMul e1264) derivative_243_7)).trans (by with_unfolding_all rfl)

theorem derivative_1266_7 : e1266.diff ⟨7, by decide⟩ = e14358 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_7) (congrArg (Expr.smartMul e1265) derivative_241_7)).trans (by with_unfolding_all rfl)

theorem derivative_1267_7 : e1267.diff ⟨7, by decide⟩ = e14361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_7) (congrArg (Expr.smartMul e1266) derivative_183_7)).trans (by with_unfolding_all rfl)

theorem derivative_1268_7 : e1268.diff ⟨7, by decide⟩ = e14362 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_7) (congrArg (Expr.smartMul e1261) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_1269_7 : e1269.diff ⟨7, by decide⟩ = e14365 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_7) (congrArg (Expr.smartMul e1268) derivative_184_7)).trans (by with_unfolding_all rfl)

theorem derivative_1270_7 : e1270.diff ⟨7, by decide⟩ = e14366 := (congrArg₂ Expr.smartAdd derivative_1267_7 derivative_1269_7).trans (by with_unfolding_all rfl)

theorem derivative_1271_7 : e1271.diff ⟨7, by decide⟩ = e14367 := (congrArg₂ Expr.smartAdd derivative_1254_7 derivative_1270_7).trans (by with_unfolding_all rfl)

theorem derivative_1272_7 : e1272.diff ⟨7, by decide⟩ = e14370 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_7) (congrArg (Expr.smartMul e1271) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1273_7 : e1273.diff ⟨7, by decide⟩ = e14371 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_7) (congrArg (Expr.smartMul e1265) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1274_7 : e1274.diff ⟨7, by decide⟩ = e14372 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_7) (congrArg (Expr.smartMul e1261) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1275_7 : e1275.diff ⟨7, by decide⟩ = e14373 := (congrArg Expr.smartNeg derivative_1274_7).trans (by with_unfolding_all rfl)

theorem derivative_1276_7 : e1276.diff ⟨7, by decide⟩ = e14374 := (congrArg₂ Expr.smartAdd derivative_1273_7 derivative_1275_7).trans (by with_unfolding_all rfl)

theorem derivative_1277_7 : e1277.diff ⟨7, by decide⟩ = e14377 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_7) (congrArg (Expr.smartMul e1276) derivative_168_7)).trans (by with_unfolding_all rfl)

theorem derivative_1278_7 : e1278.diff ⟨7, by decide⟩ = e14378 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_7) (congrArg (Expr.smartMul e1261) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1279_7 : e1279.diff ⟨7, by decide⟩ = e14379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_7) (congrArg (Expr.smartMul e1265) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1280_7 : e1280.diff ⟨7, by decide⟩ = e14380 := (congrArg₂ Expr.smartAdd derivative_1278_7 derivative_1279_7).trans (by with_unfolding_all rfl)

theorem derivative_1281_7 : e1281.diff ⟨7, by decide⟩ = e14383 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_7) (congrArg (Expr.smartMul e1280) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_1282_7 : e1282.diff ⟨7, by decide⟩ = e14384 := (congrArg₂ Expr.smartAdd derivative_1281_7 derivative_1281_7).trans (by with_unfolding_all rfl)

theorem derivative_1283_7 : e1283.diff ⟨7, by decide⟩ = e14385 := (congrArg Expr.smartNeg derivative_1282_7).trans (by with_unfolding_all rfl)

theorem derivative_1284_7 : e1284.diff ⟨7, by decide⟩ = e14388 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_7) (congrArg (Expr.smartMul e1283) derivative_257_7)).trans (by with_unfolding_all rfl)

theorem derivative_1285_7 : e1285.diff ⟨7, by decide⟩ = e14389 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_7) (congrArg (Expr.smartMul e1284) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1286_7 : e1286.diff ⟨7, by decide⟩ = e14390 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_7) (congrArg (Expr.smartMul e1280) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1287_7 : e1287.diff ⟨7, by decide⟩ = e14391 := (congrArg₂ Expr.smartAdd derivative_1285_7 derivative_1286_7).trans (by with_unfolding_all rfl)

theorem derivative_1288_7 : e1288.diff ⟨7, by decide⟩ = e14394 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_7) (congrArg (Expr.smartMul e1287) derivative_172_7)).trans (by with_unfolding_all rfl)

theorem derivative_1289_7 : e1289.diff ⟨7, by decide⟩ = e14395 := (congrArg₂ Expr.smartAdd derivative_1277_7 derivative_1288_7).trans (by with_unfolding_all rfl)

theorem derivative_1290_7 : e1290.diff ⟨7, by decide⟩ = e14398 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_7) (congrArg (Expr.smartMul e1289) derivative_251_7)).trans (by with_unfolding_all rfl)

theorem derivative_1291_7 : e1291.diff ⟨7, by decide⟩ = e14401 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_7) (congrArg (Expr.smartMul e1290) derivative_179_7)).trans (by with_unfolding_all rfl)

theorem derivative_1292_7 : e1292.diff ⟨7, by decide⟩ = e14404 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_7) (congrArg (Expr.smartMul e1284) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_1293_7 : e1293.diff ⟨7, by decide⟩ = e14407 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_7) (congrArg (Expr.smartMul e1265) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_1294_7 : e1294.diff ⟨7, by decide⟩ = e14408 := (congrArg₂ Expr.smartAdd derivative_1292_7 derivative_1293_7).trans (by with_unfolding_all rfl)

theorem derivative_1295_7 : e1295.diff ⟨7, by decide⟩ = e14411 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_7) (congrArg (Expr.smartMul e1294) derivative_181_7)).trans (by with_unfolding_all rfl)

theorem derivative_1296_7 : e1296.diff ⟨7, by decide⟩ = e14412 := (congrArg₂ Expr.smartAdd derivative_1291_7 derivative_1295_7).trans (by with_unfolding_all rfl)

theorem derivative_1297_7 : e1297.diff ⟨7, by decide⟩ = e14415 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_7) (congrArg (Expr.smartMul e1296) derivative_186_7)).trans (by with_unfolding_all rfl)

theorem derivative_1298_7 : e1298.diff ⟨7, by decide⟩ = e14416 := (congrArg₂ Expr.smartAdd derivative_1272_7 derivative_1297_7).trans (by with_unfolding_all rfl)

theorem derivative_1299_7 : e1299.diff ⟨7, by decide⟩ = e14419 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_7) (congrArg (Expr.smartMul e1287) derivative_260_7)).trans (by with_unfolding_all rfl)

theorem derivative_1300_7 : e1300.diff ⟨7, by decide⟩ = e14422 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_7) (congrArg (Expr.smartMul e1299) derivative_176_7)).trans (by with_unfolding_all rfl)

theorem derivative_1301_7 : e1301.diff ⟨7, by decide⟩ = e14423 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_7) (congrArg (Expr.smartMul e1280) derivative_158_7)).trans (by with_unfolding_all rfl)

theorem derivative_1302_7 : e1302.diff ⟨7, by decide⟩ = e14424 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_7) (congrArg (Expr.smartMul e1284) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_1303_7 : e1303.diff ⟨7, by decide⟩ = e14425 := (congrArg Expr.smartNeg derivative_1302_7).trans (by with_unfolding_all rfl)

theorem derivative_1304_7 : e1304.diff ⟨7, by decide⟩ = e14426 := (congrArg₂ Expr.smartAdd derivative_1301_7 derivative_1303_7).trans (by with_unfolding_all rfl)

theorem derivative_1305_7 : e1305.diff ⟨7, by decide⟩ = e14429 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_7) (congrArg (Expr.smartMul e1304) derivative_177_7)).trans (by with_unfolding_all rfl)

theorem derivative_1306_7 : e1306.diff ⟨7, by decide⟩ = e14430 := (congrArg₂ Expr.smartAdd derivative_1300_7 derivative_1305_7).trans (by with_unfolding_all rfl)

theorem derivative_1307_7 : e1307.diff ⟨7, by decide⟩ = e14431 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_7) (congrArg (Expr.smartMul e1306) derivative_188_7)).trans (by with_unfolding_all rfl)

theorem derivative_1308_7 : e1308.diff ⟨7, by decide⟩ = e14432 := (congrArg₂ Expr.smartAdd derivative_1298_7 derivative_1307_7).trans (by with_unfolding_all rfl)

theorem derivative_194_8 : e194.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_8).trans (by with_unfolding_all rfl)

theorem derivative_1140_8 : e1140.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_8) (congrArg (Expr.smartMul e2) derivative_194_8)).trans (by with_unfolding_all rfl)

theorem derivative_191_8 : e191.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_8) (congrArg (Expr.smartMul e6) derivative_6_8)).trans (by with_unfolding_all rfl)

theorem derivative_192_8 : e192.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_8).trans (by with_unfolding_all rfl)

theorem derivative_193_8 : e193.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_8).trans (by with_unfolding_all rfl)

theorem derivative_1141_8 : e1141.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_8) (congrArg (Expr.smartMul e1140) derivative_193_8)).trans (by with_unfolding_all rfl)

theorem derivative_1142_8 : e1142.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_8) (congrArg (Expr.smartMul e1141) derivative_5_8)).trans (by with_unfolding_all rfl)

theorem derivative_1143_8 : e1143.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_8) (congrArg (Expr.smartMul e2) derivative_6_8)).trans (by with_unfolding_all rfl)

theorem derivative_1144_8 : e1144.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_8) (congrArg (Expr.smartMul e1143) derivative_7_8)).trans (by with_unfolding_all rfl)

theorem derivative_1145_8 : e1145.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_8 derivative_1144_8).trans (by with_unfolding_all rfl)

theorem derivative_1146_8 : e1146.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_8) (congrArg (Expr.smartMul e1145) derivative_10_8)).trans (by with_unfolding_all rfl)

theorem derivative_1147_8 : e1147.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_8) (congrArg (Expr.smartMul e1145) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_1148_8 : e1148.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_8 derivative_1147_8).trans (by with_unfolding_all rfl)

theorem derivative_203_8 : e203.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_8) (congrArg (Expr.smartMul e30) derivative_13_8)).trans (by with_unfolding_all rfl)

theorem derivative_204_8 : e204.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_8).trans (by with_unfolding_all rfl)

theorem derivative_1149_8 : e1149.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_8) (congrArg (Expr.smartMul e1148) derivative_204_8)).trans (by with_unfolding_all rfl)

theorem derivative_200_8 : e200.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_8) (congrArg (Expr.smartMul e30) derivative_30_8)).trans (by with_unfolding_all rfl)

theorem derivative_201_8 : e201.diff ⟨8, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_8).trans (by with_unfolding_all rfl)

theorem derivative_202_8 : e202.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_8).trans (by with_unfolding_all rfl)

theorem derivative_1150_8 : e1150.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_8) (congrArg (Expr.smartMul e1149) derivative_202_8)).trans (by with_unfolding_all rfl)

theorem derivative_1151_8 : e1151.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_8) (congrArg (Expr.smartMul e1150) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_1152_8 : e1152.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_8) (congrArg (Expr.smartMul e1145) derivative_31_8)).trans (by with_unfolding_all rfl)

theorem derivative_1153_8 : e1153.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_8 derivative_1152_8).trans (by with_unfolding_all rfl)

theorem derivative_1154_8 : e1154.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_8) (congrArg (Expr.smartMul e1153) derivative_32_8)).trans (by with_unfolding_all rfl)

theorem derivative_1155_8 : e1155.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_8 derivative_1154_8).trans (by with_unfolding_all rfl)

theorem derivative_1156_8 : e1156.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_8).trans (by with_unfolding_all rfl)

theorem derivative_1157_8 : e1157.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_8) (congrArg (Expr.smartMul e1156) derivative_199_8)).trans (by with_unfolding_all rfl)

theorem derivative_1158_8 : e1158.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_8) (congrArg (Expr.smartMul e1157) derivative_197_8)).trans (by with_unfolding_all rfl)

theorem derivative_1159_8 : e1159.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_8) (congrArg (Expr.smartMul e1158) derivative_68_8)).trans (by with_unfolding_all rfl)

theorem derivative_1160_8 : e1160.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_8) (congrArg (Expr.smartMul e1153) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1161_8 : e1161.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_8) (congrArg (Expr.smartMul e1160) derivative_69_8)).trans (by with_unfolding_all rfl)

theorem derivative_1162_8 : e1162.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_8 derivative_1161_8).trans (by with_unfolding_all rfl)

theorem derivative_1163_8 : e1163.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_8 derivative_1162_8).trans (by with_unfolding_all rfl)

theorem derivative_1164_8 : e1164.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_8) (congrArg (Expr.smartMul e1163) derivative_66_8)).trans (by with_unfolding_all rfl)

theorem derivative_1165_8 : e1165.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_8) (congrArg (Expr.smartMul e1157) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1166_8 : e1166.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_8) (congrArg (Expr.smartMul e1153) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1167_8 : e1167.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_8).trans (by with_unfolding_all rfl)

theorem derivative_1168_8 : e1168.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_8 derivative_1167_8).trans (by with_unfolding_all rfl)

theorem derivative_1169_8 : e1169.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_8) (congrArg (Expr.smartMul e1168) derivative_52_8)).trans (by with_unfolding_all rfl)

theorem derivative_1170_8 : e1170.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_8) (congrArg (Expr.smartMul e1153) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1171_8 : e1171.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_8) (congrArg (Expr.smartMul e1157) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1172_8 : e1172.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_8 derivative_1171_8).trans (by with_unfolding_all rfl)

theorem derivative_1173_8 : e1173.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_8) (congrArg (Expr.smartMul e1172) derivative_45_8)).trans (by with_unfolding_all rfl)

theorem derivative_1174_8 : e1174.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_8 derivative_1173_8).trans (by with_unfolding_all rfl)

theorem derivative_1175_8 : e1175.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_8).trans (by with_unfolding_all rfl)

theorem derivative_1176_8 : e1176.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_8) (congrArg (Expr.smartMul e1175) derivative_213_8)).trans (by with_unfolding_all rfl)

theorem derivative_1177_8 : e1177.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_8) (congrArg (Expr.smartMul e1176) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1178_8 : e1178.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_8) (congrArg (Expr.smartMul e1172) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1179_8 : e1179.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_8 derivative_1178_8).trans (by with_unfolding_all rfl)

theorem derivative_1180_8 : e1180.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_8) (congrArg (Expr.smartMul e1179) derivative_56_8)).trans (by with_unfolding_all rfl)

theorem derivative_1181_8 : e1181.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_8 derivative_1180_8).trans (by with_unfolding_all rfl)

theorem derivative_1182_8 : e1182.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_8) (congrArg (Expr.smartMul e1181) derivative_207_8)).trans (by with_unfolding_all rfl)

theorem derivative_1183_8 : e1183.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_8) (congrArg (Expr.smartMul e1182) derivative_63_8)).trans (by with_unfolding_all rfl)

theorem derivative_1184_8 : e1184.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_8) (congrArg (Expr.smartMul e1176) derivative_38_8)).trans (by with_unfolding_all rfl)

theorem derivative_1185_8 : e1185.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_8) (congrArg (Expr.smartMul e1157) derivative_49_8)).trans (by with_unfolding_all rfl)

theorem derivative_1186_8 : e1186.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_8 derivative_1185_8).trans (by with_unfolding_all rfl)

theorem derivative_1187_8 : e1187.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_8) (congrArg (Expr.smartMul e1186) derivative_65_8)).trans (by with_unfolding_all rfl)

theorem derivative_1188_8 : e1188.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_8 derivative_1187_8).trans (by with_unfolding_all rfl)

theorem derivative_1189_8 : e1189.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_8) (congrArg (Expr.smartMul e1188) derivative_71_8)).trans (by with_unfolding_all rfl)

theorem derivative_1190_8 : e1190.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_8 derivative_1189_8).trans (by with_unfolding_all rfl)

theorem derivative_1191_8 : e1191.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_8) (congrArg (Expr.smartMul e1179) derivative_216_8)).trans (by with_unfolding_all rfl)

theorem derivative_1192_8 : e1192.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_8) (congrArg (Expr.smartMul e1191) derivative_60_8)).trans (by with_unfolding_all rfl)

theorem derivative_1193_8 : e1193.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_8) (congrArg (Expr.smartMul e1172) derivative_42_8)).trans (by with_unfolding_all rfl)

theorem derivative_1194_8 : e1194.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_8) (congrArg (Expr.smartMul e1176) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_1195_8 : e1195.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_8).trans (by with_unfolding_all rfl)

theorem derivative_1196_8 : e1196.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_8 derivative_1195_8).trans (by with_unfolding_all rfl)

theorem derivative_1197_8 : e1197.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_8) (congrArg (Expr.smartMul e1196) derivative_61_8)).trans (by with_unfolding_all rfl)

theorem derivative_1198_8 : e1198.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_8 derivative_1197_8).trans (by with_unfolding_all rfl)

theorem derivative_1199_8 : e1199.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_8) (congrArg (Expr.smartMul e1198) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_1200_8 : e1200.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_8 derivative_1199_8).trans (by with_unfolding_all rfl)

theorem derivative_1201_8 : e1201.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_8) (congrArg (Expr.smartMul e1198) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_1202_8 : e1202.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_8 derivative_1201_8).trans (by with_unfolding_all rfl)

theorem derivative_1203_8 : e1203.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_8) (congrArg (Expr.smartMul e1202) derivative_226_8)).trans (by with_unfolding_all rfl)

theorem derivative_1204_8 : e1204.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_8) (congrArg (Expr.smartMul e1203) derivative_224_8)).trans (by with_unfolding_all rfl)

theorem derivative_1205_8 : e1205.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_8) (congrArg (Expr.smartMul e1204) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_1206_8 : e1206.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_8) (congrArg (Expr.smartMul e1198) derivative_90_8)).trans (by with_unfolding_all rfl)

theorem derivative_1207_8 : e1207.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_8 derivative_1206_8).trans (by with_unfolding_all rfl)

theorem derivative_1208_8 : e1208.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_8) (congrArg (Expr.smartMul e1207) derivative_91_8)).trans (by with_unfolding_all rfl)

theorem derivative_1209_8 : e1209.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_8 derivative_1208_8).trans (by with_unfolding_all rfl)

theorem derivative_1210_8 : e1210.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_8).trans (by with_unfolding_all rfl)

theorem derivative_1211_8 : e1211.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_8) (congrArg (Expr.smartMul e1210) derivative_221_8)).trans (by with_unfolding_all rfl)

theorem derivative_1212_8 : e1212.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_8) (congrArg (Expr.smartMul e1211) derivative_219_8)).trans (by with_unfolding_all rfl)

theorem derivative_1213_8 : e1213.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_8) (congrArg (Expr.smartMul e1212) derivative_126_8)).trans (by with_unfolding_all rfl)

theorem derivative_1214_8 : e1214.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_8) (congrArg (Expr.smartMul e1207) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1215_8 : e1215.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_8) (congrArg (Expr.smartMul e1214) derivative_127_8)).trans (by with_unfolding_all rfl)

theorem derivative_1216_8 : e1216.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_8 derivative_1215_8).trans (by with_unfolding_all rfl)

theorem derivative_1217_8 : e1217.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_8 derivative_1216_8).trans (by with_unfolding_all rfl)

theorem derivative_1218_8 : e1218.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_8) (congrArg (Expr.smartMul e1217) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1219_8 : e1219.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_8) (congrArg (Expr.smartMul e1211) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1220_8 : e1220.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_8) (congrArg (Expr.smartMul e1207) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1221_8 : e1221.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_8).trans (by with_unfolding_all rfl)

theorem derivative_1222_8 : e1222.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_8 derivative_1221_8).trans (by with_unfolding_all rfl)

theorem derivative_1223_8 : e1223.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_8) (congrArg (Expr.smartMul e1222) derivative_111_8)).trans (by with_unfolding_all rfl)

theorem derivative_1224_8 : e1224.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_8) (congrArg (Expr.smartMul e1207) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1225_8 : e1225.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_8) (congrArg (Expr.smartMul e1211) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1226_8 : e1226.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_8 derivative_1225_8).trans (by with_unfolding_all rfl)

theorem derivative_1227_8 : e1227.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_8) (congrArg (Expr.smartMul e1226) derivative_104_8)).trans (by with_unfolding_all rfl)

theorem derivative_1228_8 : e1228.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_8 derivative_1227_8).trans (by with_unfolding_all rfl)

theorem derivative_1229_8 : e1229.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_8).trans (by with_unfolding_all rfl)

theorem derivative_1230_8 : e1230.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_8) (congrArg (Expr.smartMul e1229) derivative_235_8)).trans (by with_unfolding_all rfl)

theorem derivative_1231_8 : e1231.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_8) (congrArg (Expr.smartMul e1230) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1232_8 : e1232.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_8) (congrArg (Expr.smartMul e1226) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1233_8 : e1233.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_8 derivative_1232_8).trans (by with_unfolding_all rfl)

theorem derivative_1234_8 : e1234.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_8) (congrArg (Expr.smartMul e1233) derivative_115_8)).trans (by with_unfolding_all rfl)

theorem derivative_1235_8 : e1235.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_8 derivative_1234_8).trans (by with_unfolding_all rfl)

theorem derivative_1236_8 : e1236.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_8) (congrArg (Expr.smartMul e1235) derivative_229_8)).trans (by with_unfolding_all rfl)

theorem derivative_1237_8 : e1237.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_8) (congrArg (Expr.smartMul e1236) derivative_122_8)).trans (by with_unfolding_all rfl)

theorem derivative_1238_8 : e1238.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_8) (congrArg (Expr.smartMul e1230) derivative_97_8)).trans (by with_unfolding_all rfl)

theorem derivative_1239_8 : e1239.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_8) (congrArg (Expr.smartMul e1211) derivative_108_8)).trans (by with_unfolding_all rfl)

theorem derivative_1240_8 : e1240.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_8 derivative_1239_8).trans (by with_unfolding_all rfl)

theorem derivative_1241_8 : e1241.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_8) (congrArg (Expr.smartMul e1240) derivative_124_8)).trans (by with_unfolding_all rfl)

theorem derivative_1242_8 : e1242.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_8 derivative_1241_8).trans (by with_unfolding_all rfl)

theorem derivative_1243_8 : e1243.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_8) (congrArg (Expr.smartMul e1242) derivative_129_8)).trans (by with_unfolding_all rfl)

theorem derivative_1244_8 : e1244.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_8 derivative_1243_8).trans (by with_unfolding_all rfl)

theorem derivative_1245_8 : e1245.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_8) (congrArg (Expr.smartMul e1233) derivative_238_8)).trans (by with_unfolding_all rfl)

theorem derivative_1246_8 : e1246.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_8) (congrArg (Expr.smartMul e1245) derivative_119_8)).trans (by with_unfolding_all rfl)

theorem derivative_1247_8 : e1247.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_8) (congrArg (Expr.smartMul e1226) derivative_101_8)).trans (by with_unfolding_all rfl)

theorem derivative_1248_8 : e1248.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_8) (congrArg (Expr.smartMul e1230) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_1249_8 : e1249.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_8).trans (by with_unfolding_all rfl)

theorem derivative_1250_8 : e1250.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_8 derivative_1249_8).trans (by with_unfolding_all rfl)

theorem derivative_1251_8 : e1251.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_8) (congrArg (Expr.smartMul e1250) derivative_120_8)).trans (by with_unfolding_all rfl)

theorem derivative_1252_8 : e1252.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_8 derivative_1251_8).trans (by with_unfolding_all rfl)

theorem derivative_1253_8 : e1253.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_8) (congrArg (Expr.smartMul e1252) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_1254_8 : e1254.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_8 derivative_1253_8).trans (by with_unfolding_all rfl)

theorem derivative_1255_8 : e1255.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_8) (congrArg (Expr.smartMul e1252) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_1256_8 : e1256.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_8 derivative_1255_8).trans (by with_unfolding_all rfl)

theorem derivative_1257_8 : e1257.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_8) (congrArg (Expr.smartMul e1256) derivative_248_8)).trans (by with_unfolding_all rfl)

theorem derivative_1258_8 : e1258.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_8) (congrArg (Expr.smartMul e1257) derivative_246_8)).trans (by with_unfolding_all rfl)

theorem derivative_1259_8 : e1259.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_8) (congrArg (Expr.smartMul e1258) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_1260_8 : e1260.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_8) (congrArg (Expr.smartMul e1252) derivative_147_8)).trans (by with_unfolding_all rfl)

theorem derivative_1261_8 : e1261.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_8 derivative_1260_8).trans (by with_unfolding_all rfl)

theorem derivative_1262_8 : e1262.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_8) (congrArg (Expr.smartMul e1261) derivative_148_8)).trans (by with_unfolding_all rfl)

theorem derivative_1263_8 : e1263.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_8 derivative_1262_8).trans (by with_unfolding_all rfl)

theorem derivative_1264_8 : e1264.diff ⟨8, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_8).trans (by with_unfolding_all rfl)

theorem derivative_1265_8 : e1265.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_8) (congrArg (Expr.smartMul e1264) derivative_243_8)).trans (by with_unfolding_all rfl)

theorem derivative_1266_8 : e1266.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_8) (congrArg (Expr.smartMul e1265) derivative_241_8)).trans (by with_unfolding_all rfl)

theorem derivative_1267_8 : e1267.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_8) (congrArg (Expr.smartMul e1266) derivative_183_8)).trans (by with_unfolding_all rfl)

theorem derivative_1268_8 : e1268.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_8) (congrArg (Expr.smartMul e1261) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_1269_8 : e1269.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_8) (congrArg (Expr.smartMul e1268) derivative_184_8)).trans (by with_unfolding_all rfl)

theorem derivative_1270_8 : e1270.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_8 derivative_1269_8).trans (by with_unfolding_all rfl)

theorem derivative_1271_8 : e1271.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_8 derivative_1270_8).trans (by with_unfolding_all rfl)

theorem derivative_1272_8 : e1272.diff ⟨8, by decide⟩ = e14433 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_8) (congrArg (Expr.smartMul e1271) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1273_8 : e1273.diff ⟨8, by decide⟩ = e14434 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_8) (congrArg (Expr.smartMul e1265) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1274_8 : e1274.diff ⟨8, by decide⟩ = e14435 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_8) (congrArg (Expr.smartMul e1261) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1275_8 : e1275.diff ⟨8, by decide⟩ = e14436 := (congrArg Expr.smartNeg derivative_1274_8).trans (by with_unfolding_all rfl)

theorem derivative_1276_8 : e1276.diff ⟨8, by decide⟩ = e14437 := (congrArg₂ Expr.smartAdd derivative_1273_8 derivative_1275_8).trans (by with_unfolding_all rfl)

theorem derivative_1277_8 : e1277.diff ⟨8, by decide⟩ = e14440 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_8) (congrArg (Expr.smartMul e1276) derivative_168_8)).trans (by with_unfolding_all rfl)

theorem derivative_1278_8 : e1278.diff ⟨8, by decide⟩ = e14441 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_8) (congrArg (Expr.smartMul e1261) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1279_8 : e1279.diff ⟨8, by decide⟩ = e14442 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_8) (congrArg (Expr.smartMul e1265) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1280_8 : e1280.diff ⟨8, by decide⟩ = e14443 := (congrArg₂ Expr.smartAdd derivative_1278_8 derivative_1279_8).trans (by with_unfolding_all rfl)

theorem derivative_1281_8 : e1281.diff ⟨8, by decide⟩ = e14446 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_8) (congrArg (Expr.smartMul e1280) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_1282_8 : e1282.diff ⟨8, by decide⟩ = e14447 := (congrArg₂ Expr.smartAdd derivative_1281_8 derivative_1281_8).trans (by with_unfolding_all rfl)

theorem derivative_1283_8 : e1283.diff ⟨8, by decide⟩ = e14448 := (congrArg Expr.smartNeg derivative_1282_8).trans (by with_unfolding_all rfl)

theorem derivative_1284_8 : e1284.diff ⟨8, by decide⟩ = e14451 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_8) (congrArg (Expr.smartMul e1283) derivative_257_8)).trans (by with_unfolding_all rfl)

theorem derivative_1285_8 : e1285.diff ⟨8, by decide⟩ = e14454 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_8) (congrArg (Expr.smartMul e1284) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1286_8 : e1286.diff ⟨8, by decide⟩ = e14457 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_8) (congrArg (Expr.smartMul e1280) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1287_8 : e1287.diff ⟨8, by decide⟩ = e14458 := (congrArg₂ Expr.smartAdd derivative_1285_8 derivative_1286_8).trans (by with_unfolding_all rfl)

theorem derivative_1288_8 : e1288.diff ⟨8, by decide⟩ = e14461 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_8) (congrArg (Expr.smartMul e1287) derivative_172_8)).trans (by with_unfolding_all rfl)

theorem derivative_1289_8 : e1289.diff ⟨8, by decide⟩ = e14462 := (congrArg₂ Expr.smartAdd derivative_1277_8 derivative_1288_8).trans (by with_unfolding_all rfl)

theorem derivative_1290_8 : e1290.diff ⟨8, by decide⟩ = e14465 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_8) (congrArg (Expr.smartMul e1289) derivative_251_8)).trans (by with_unfolding_all rfl)

theorem derivative_1291_8 : e1291.diff ⟨8, by decide⟩ = e14468 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_8) (congrArg (Expr.smartMul e1290) derivative_179_8)).trans (by with_unfolding_all rfl)

theorem derivative_1292_8 : e1292.diff ⟨8, by decide⟩ = e14469 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_8) (congrArg (Expr.smartMul e1284) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_1293_8 : e1293.diff ⟨8, by decide⟩ = e14470 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_8) (congrArg (Expr.smartMul e1265) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_1294_8 : e1294.diff ⟨8, by decide⟩ = e14471 := (congrArg₂ Expr.smartAdd derivative_1292_8 derivative_1293_8).trans (by with_unfolding_all rfl)

theorem derivative_1295_8 : e1295.diff ⟨8, by decide⟩ = e14474 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_8) (congrArg (Expr.smartMul e1294) derivative_181_8)).trans (by with_unfolding_all rfl)

theorem derivative_1296_8 : e1296.diff ⟨8, by decide⟩ = e14475 := (congrArg₂ Expr.smartAdd derivative_1291_8 derivative_1295_8).trans (by with_unfolding_all rfl)

theorem derivative_1297_8 : e1297.diff ⟨8, by decide⟩ = e14476 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_8) (congrArg (Expr.smartMul e1296) derivative_186_8)).trans (by with_unfolding_all rfl)

theorem derivative_1298_8 : e1298.diff ⟨8, by decide⟩ = e14477 := (congrArg₂ Expr.smartAdd derivative_1272_8 derivative_1297_8).trans (by with_unfolding_all rfl)

theorem derivative_1299_8 : e1299.diff ⟨8, by decide⟩ = e14480 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_8) (congrArg (Expr.smartMul e1287) derivative_260_8)).trans (by with_unfolding_all rfl)

theorem derivative_1300_8 : e1300.diff ⟨8, by decide⟩ = e14483 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_8) (congrArg (Expr.smartMul e1299) derivative_176_8)).trans (by with_unfolding_all rfl)

theorem derivative_1301_8 : e1301.diff ⟨8, by decide⟩ = e14486 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_8) (congrArg (Expr.smartMul e1280) derivative_158_8)).trans (by with_unfolding_all rfl)

theorem derivative_1302_8 : e1302.diff ⟨8, by decide⟩ = e14489 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_8) (congrArg (Expr.smartMul e1284) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_1303_8 : e1303.diff ⟨8, by decide⟩ = e14490 := (congrArg Expr.smartNeg derivative_1302_8).trans (by with_unfolding_all rfl)

theorem derivative_1304_8 : e1304.diff ⟨8, by decide⟩ = e14491 := (congrArg₂ Expr.smartAdd derivative_1301_8 derivative_1303_8).trans (by with_unfolding_all rfl)

theorem derivative_1305_8 : e1305.diff ⟨8, by decide⟩ = e14494 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_8) (congrArg (Expr.smartMul e1304) derivative_177_8)).trans (by with_unfolding_all rfl)

theorem derivative_1306_8 : e1306.diff ⟨8, by decide⟩ = e14495 := (congrArg₂ Expr.smartAdd derivative_1300_8 derivative_1305_8).trans (by with_unfolding_all rfl)

theorem derivative_1307_8 : e1307.diff ⟨8, by decide⟩ = e14496 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_8) (congrArg (Expr.smartMul e1306) derivative_188_8)).trans (by with_unfolding_all rfl)

theorem derivative_1308_8 : e1308.diff ⟨8, by decide⟩ = e14497 := (congrArg₂ Expr.smartAdd derivative_1298_8 derivative_1307_8).trans (by with_unfolding_all rfl)

theorem derivative_194_9 : e194.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_9).trans (by with_unfolding_all rfl)

theorem derivative_1140_9 : e1140.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_9) (congrArg (Expr.smartMul e2) derivative_194_9)).trans (by with_unfolding_all rfl)

theorem derivative_191_9 : e191.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_9) (congrArg (Expr.smartMul e6) derivative_6_9)).trans (by with_unfolding_all rfl)

theorem derivative_192_9 : e192.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_9).trans (by with_unfolding_all rfl)

theorem derivative_193_9 : e193.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_9).trans (by with_unfolding_all rfl)

theorem derivative_1141_9 : e1141.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_9) (congrArg (Expr.smartMul e1140) derivative_193_9)).trans (by with_unfolding_all rfl)

theorem derivative_1142_9 : e1142.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_9) (congrArg (Expr.smartMul e1141) derivative_5_9)).trans (by with_unfolding_all rfl)

theorem derivative_1143_9 : e1143.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_9) (congrArg (Expr.smartMul e2) derivative_6_9)).trans (by with_unfolding_all rfl)

theorem derivative_1144_9 : e1144.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_9) (congrArg (Expr.smartMul e1143) derivative_7_9)).trans (by with_unfolding_all rfl)

theorem derivative_1145_9 : e1145.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_9 derivative_1144_9).trans (by with_unfolding_all rfl)

theorem derivative_1146_9 : e1146.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_9) (congrArg (Expr.smartMul e1145) derivative_10_9)).trans (by with_unfolding_all rfl)

theorem derivative_1147_9 : e1147.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_9) (congrArg (Expr.smartMul e1145) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_1148_9 : e1148.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_9 derivative_1147_9).trans (by with_unfolding_all rfl)

theorem derivative_203_9 : e203.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_9) (congrArg (Expr.smartMul e30) derivative_13_9)).trans (by with_unfolding_all rfl)

theorem derivative_204_9 : e204.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_9).trans (by with_unfolding_all rfl)

theorem derivative_1149_9 : e1149.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_9) (congrArg (Expr.smartMul e1148) derivative_204_9)).trans (by with_unfolding_all rfl)

theorem derivative_200_9 : e200.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_9) (congrArg (Expr.smartMul e30) derivative_30_9)).trans (by with_unfolding_all rfl)

theorem derivative_201_9 : e201.diff ⟨9, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_9).trans (by with_unfolding_all rfl)

theorem derivative_202_9 : e202.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_9).trans (by with_unfolding_all rfl)

theorem derivative_1150_9 : e1150.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_9) (congrArg (Expr.smartMul e1149) derivative_202_9)).trans (by with_unfolding_all rfl)

theorem derivative_1151_9 : e1151.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_9) (congrArg (Expr.smartMul e1150) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_1152_9 : e1152.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_9) (congrArg (Expr.smartMul e1145) derivative_31_9)).trans (by with_unfolding_all rfl)

theorem derivative_1153_9 : e1153.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_9 derivative_1152_9).trans (by with_unfolding_all rfl)

theorem derivative_1154_9 : e1154.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_9) (congrArg (Expr.smartMul e1153) derivative_32_9)).trans (by with_unfolding_all rfl)

theorem derivative_1155_9 : e1155.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_9 derivative_1154_9).trans (by with_unfolding_all rfl)

theorem derivative_1156_9 : e1156.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_9).trans (by with_unfolding_all rfl)

theorem derivative_1157_9 : e1157.diff ⟨9, by decide⟩ = e14498 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_9) (congrArg (Expr.smartMul e1156) derivative_199_9)).trans (by with_unfolding_all rfl)

theorem derivative_1158_9 : e1158.diff ⟨9, by decide⟩ = e14501 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_9) (congrArg (Expr.smartMul e1157) derivative_197_9)).trans (by with_unfolding_all rfl)

theorem derivative_1159_9 : e1159.diff ⟨9, by decide⟩ = e14502 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_9) (congrArg (Expr.smartMul e1158) derivative_68_9)).trans (by with_unfolding_all rfl)

theorem derivative_1160_9 : e1160.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_9) (congrArg (Expr.smartMul e1153) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1161_9 : e1161.diff ⟨9, by decide⟩ = e14503 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_9) (congrArg (Expr.smartMul e1160) derivative_69_9)).trans (by with_unfolding_all rfl)

theorem derivative_1162_9 : e1162.diff ⟨9, by decide⟩ = e14504 := (congrArg₂ Expr.smartAdd derivative_1159_9 derivative_1161_9).trans (by with_unfolding_all rfl)

theorem derivative_1163_9 : e1163.diff ⟨9, by decide⟩ = e14504 := (congrArg₂ Expr.smartAdd derivative_1146_9 derivative_1162_9).trans (by with_unfolding_all rfl)

theorem derivative_1164_9 : e1164.diff ⟨9, by decide⟩ = e14507 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_9) (congrArg (Expr.smartMul e1163) derivative_66_9)).trans (by with_unfolding_all rfl)

theorem derivative_1165_9 : e1165.diff ⟨9, by decide⟩ = e14508 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_9) (congrArg (Expr.smartMul e1157) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1166_9 : e1166.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_9) (congrArg (Expr.smartMul e1153) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1167_9 : e1167.diff ⟨9, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_9).trans (by with_unfolding_all rfl)

theorem derivative_1168_9 : e1168.diff ⟨9, by decide⟩ = e14508 := (congrArg₂ Expr.smartAdd derivative_1165_9 derivative_1167_9).trans (by with_unfolding_all rfl)

theorem derivative_1169_9 : e1169.diff ⟨9, by decide⟩ = e14511 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_9) (congrArg (Expr.smartMul e1168) derivative_52_9)).trans (by with_unfolding_all rfl)

theorem derivative_1170_9 : e1170.diff ⟨9, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_9) (congrArg (Expr.smartMul e1153) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1171_9 : e1171.diff ⟨9, by decide⟩ = e14512 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_9) (congrArg (Expr.smartMul e1157) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1172_9 : e1172.diff ⟨9, by decide⟩ = e14512 := (congrArg₂ Expr.smartAdd derivative_1170_9 derivative_1171_9).trans (by with_unfolding_all rfl)

theorem derivative_1173_9 : e1173.diff ⟨9, by decide⟩ = e14515 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_9) (congrArg (Expr.smartMul e1172) derivative_45_9)).trans (by with_unfolding_all rfl)

theorem derivative_1174_9 : e1174.diff ⟨9, by decide⟩ = e14516 := (congrArg₂ Expr.smartAdd derivative_1173_9 derivative_1173_9).trans (by with_unfolding_all rfl)

theorem derivative_1175_9 : e1175.diff ⟨9, by decide⟩ = e14517 := (congrArg Expr.smartNeg derivative_1174_9).trans (by with_unfolding_all rfl)

theorem derivative_1176_9 : e1176.diff ⟨9, by decide⟩ = e14520 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_9) (congrArg (Expr.smartMul e1175) derivative_213_9)).trans (by with_unfolding_all rfl)

theorem derivative_1177_9 : e1177.diff ⟨9, by decide⟩ = e14521 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_9) (congrArg (Expr.smartMul e1176) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1178_9 : e1178.diff ⟨9, by decide⟩ = e14522 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_9) (congrArg (Expr.smartMul e1172) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1179_9 : e1179.diff ⟨9, by decide⟩ = e14523 := (congrArg₂ Expr.smartAdd derivative_1177_9 derivative_1178_9).trans (by with_unfolding_all rfl)

theorem derivative_1180_9 : e1180.diff ⟨9, by decide⟩ = e14526 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_9) (congrArg (Expr.smartMul e1179) derivative_56_9)).trans (by with_unfolding_all rfl)

theorem derivative_1181_9 : e1181.diff ⟨9, by decide⟩ = e14527 := (congrArg₂ Expr.smartAdd derivative_1169_9 derivative_1180_9).trans (by with_unfolding_all rfl)

theorem derivative_1182_9 : e1182.diff ⟨9, by decide⟩ = e14530 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_9) (congrArg (Expr.smartMul e1181) derivative_207_9)).trans (by with_unfolding_all rfl)

theorem derivative_1183_9 : e1183.diff ⟨9, by decide⟩ = e14533 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_9) (congrArg (Expr.smartMul e1182) derivative_63_9)).trans (by with_unfolding_all rfl)

theorem derivative_1184_9 : e1184.diff ⟨9, by decide⟩ = e14536 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_9) (congrArg (Expr.smartMul e1176) derivative_38_9)).trans (by with_unfolding_all rfl)

theorem derivative_1185_9 : e1185.diff ⟨9, by decide⟩ = e14539 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_9) (congrArg (Expr.smartMul e1157) derivative_49_9)).trans (by with_unfolding_all rfl)

theorem derivative_1186_9 : e1186.diff ⟨9, by decide⟩ = e14540 := (congrArg₂ Expr.smartAdd derivative_1184_9 derivative_1185_9).trans (by with_unfolding_all rfl)

theorem derivative_1187_9 : e1187.diff ⟨9, by decide⟩ = e14543 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_9) (congrArg (Expr.smartMul e1186) derivative_65_9)).trans (by with_unfolding_all rfl)

theorem derivative_1188_9 : e1188.diff ⟨9, by decide⟩ = e14544 := (congrArg₂ Expr.smartAdd derivative_1183_9 derivative_1187_9).trans (by with_unfolding_all rfl)

theorem derivative_1189_9 : e1189.diff ⟨9, by decide⟩ = e14547 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_9) (congrArg (Expr.smartMul e1188) derivative_71_9)).trans (by with_unfolding_all rfl)

theorem derivative_1190_9 : e1190.diff ⟨9, by decide⟩ = e14548 := (congrArg₂ Expr.smartAdd derivative_1164_9 derivative_1189_9).trans (by with_unfolding_all rfl)

theorem derivative_1191_9 : e1191.diff ⟨9, by decide⟩ = e14551 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_9) (congrArg (Expr.smartMul e1179) derivative_216_9)).trans (by with_unfolding_all rfl)

theorem derivative_1192_9 : e1192.diff ⟨9, by decide⟩ = e14554 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_9) (congrArg (Expr.smartMul e1191) derivative_60_9)).trans (by with_unfolding_all rfl)

theorem derivative_1193_9 : e1193.diff ⟨9, by decide⟩ = e14555 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_9) (congrArg (Expr.smartMul e1172) derivative_42_9)).trans (by with_unfolding_all rfl)

theorem derivative_1194_9 : e1194.diff ⟨9, by decide⟩ = e14556 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_9) (congrArg (Expr.smartMul e1176) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_1195_9 : e1195.diff ⟨9, by decide⟩ = e14557 := (congrArg Expr.smartNeg derivative_1194_9).trans (by with_unfolding_all rfl)

theorem derivative_1196_9 : e1196.diff ⟨9, by decide⟩ = e14558 := (congrArg₂ Expr.smartAdd derivative_1193_9 derivative_1195_9).trans (by with_unfolding_all rfl)

theorem derivative_1197_9 : e1197.diff ⟨9, by decide⟩ = e14561 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_9) (congrArg (Expr.smartMul e1196) derivative_61_9)).trans (by with_unfolding_all rfl)

theorem derivative_1198_9 : e1198.diff ⟨9, by decide⟩ = e14562 := (congrArg₂ Expr.smartAdd derivative_1192_9 derivative_1197_9).trans (by with_unfolding_all rfl)

theorem derivative_1199_9 : e1199.diff ⟨9, by decide⟩ = e14563 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_9) (congrArg (Expr.smartMul e1198) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_1200_9 : e1200.diff ⟨9, by decide⟩ = e14564 := (congrArg₂ Expr.smartAdd derivative_1190_9 derivative_1199_9).trans (by with_unfolding_all rfl)

theorem derivative_1201_9 : e1201.diff ⟨9, by decide⟩ = e14567 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_9) (congrArg (Expr.smartMul e1198) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_1202_9 : e1202.diff ⟨9, by decide⟩ = e14568 := (congrArg₂ Expr.smartAdd derivative_1201_9 derivative_1201_9).trans (by with_unfolding_all rfl)

theorem derivative_1203_9 : e1203.diff ⟨9, by decide⟩ = e14571 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_9) (congrArg (Expr.smartMul e1202) derivative_226_9)).trans (by with_unfolding_all rfl)

theorem derivative_1204_9 : e1204.diff ⟨9, by decide⟩ = e14574 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_9) (congrArg (Expr.smartMul e1203) derivative_224_9)).trans (by with_unfolding_all rfl)

theorem derivative_1205_9 : e1205.diff ⟨9, by decide⟩ = e14577 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_9) (congrArg (Expr.smartMul e1204) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_1206_9 : e1206.diff ⟨9, by decide⟩ = e14580 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_9) (congrArg (Expr.smartMul e1198) derivative_90_9)).trans (by with_unfolding_all rfl)

theorem derivative_1207_9 : e1207.diff ⟨9, by decide⟩ = e14581 := (congrArg₂ Expr.smartAdd derivative_1205_9 derivative_1206_9).trans (by with_unfolding_all rfl)

theorem derivative_1208_9 : e1208.diff ⟨9, by decide⟩ = e14584 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_9) (congrArg (Expr.smartMul e1207) derivative_91_9)).trans (by with_unfolding_all rfl)

theorem derivative_1209_9 : e1209.diff ⟨9, by decide⟩ = e14585 := (congrArg₂ Expr.smartAdd derivative_1208_9 derivative_1208_9).trans (by with_unfolding_all rfl)

theorem derivative_1210_9 : e1210.diff ⟨9, by decide⟩ = e14586 := (congrArg Expr.smartNeg derivative_1209_9).trans (by with_unfolding_all rfl)

theorem derivative_1211_9 : e1211.diff ⟨9, by decide⟩ = e14589 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_9) (congrArg (Expr.smartMul e1210) derivative_221_9)).trans (by with_unfolding_all rfl)

theorem derivative_1212_9 : e1212.diff ⟨9, by decide⟩ = e14592 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_9) (congrArg (Expr.smartMul e1211) derivative_219_9)).trans (by with_unfolding_all rfl)

theorem derivative_1213_9 : e1213.diff ⟨9, by decide⟩ = e14595 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_9) (congrArg (Expr.smartMul e1212) derivative_126_9)).trans (by with_unfolding_all rfl)

theorem derivative_1214_9 : e1214.diff ⟨9, by decide⟩ = e14596 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_9) (congrArg (Expr.smartMul e1207) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1215_9 : e1215.diff ⟨9, by decide⟩ = e14599 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_9) (congrArg (Expr.smartMul e1214) derivative_127_9)).trans (by with_unfolding_all rfl)

theorem derivative_1216_9 : e1216.diff ⟨9, by decide⟩ = e14600 := (congrArg₂ Expr.smartAdd derivative_1213_9 derivative_1215_9).trans (by with_unfolding_all rfl)

theorem derivative_1217_9 : e1217.diff ⟨9, by decide⟩ = e14601 := (congrArg₂ Expr.smartAdd derivative_1200_9 derivative_1216_9).trans (by with_unfolding_all rfl)

theorem derivative_1218_9 : e1218.diff ⟨9, by decide⟩ = e14604 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_9) (congrArg (Expr.smartMul e1217) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1219_9 : e1219.diff ⟨9, by decide⟩ = e14605 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_9) (congrArg (Expr.smartMul e1211) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1220_9 : e1220.diff ⟨9, by decide⟩ = e14606 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_9) (congrArg (Expr.smartMul e1207) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1221_9 : e1221.diff ⟨9, by decide⟩ = e14607 := (congrArg Expr.smartNeg derivative_1220_9).trans (by with_unfolding_all rfl)

theorem derivative_1222_9 : e1222.diff ⟨9, by decide⟩ = e14608 := (congrArg₂ Expr.smartAdd derivative_1219_9 derivative_1221_9).trans (by with_unfolding_all rfl)

theorem derivative_1223_9 : e1223.diff ⟨9, by decide⟩ = e14611 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_9) (congrArg (Expr.smartMul e1222) derivative_111_9)).trans (by with_unfolding_all rfl)

theorem derivative_1224_9 : e1224.diff ⟨9, by decide⟩ = e14612 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_9) (congrArg (Expr.smartMul e1207) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1225_9 : e1225.diff ⟨9, by decide⟩ = e14613 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_9) (congrArg (Expr.smartMul e1211) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1226_9 : e1226.diff ⟨9, by decide⟩ = e14614 := (congrArg₂ Expr.smartAdd derivative_1224_9 derivative_1225_9).trans (by with_unfolding_all rfl)

theorem derivative_1227_9 : e1227.diff ⟨9, by decide⟩ = e14617 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_9) (congrArg (Expr.smartMul e1226) derivative_104_9)).trans (by with_unfolding_all rfl)

theorem derivative_1228_9 : e1228.diff ⟨9, by decide⟩ = e14618 := (congrArg₂ Expr.smartAdd derivative_1227_9 derivative_1227_9).trans (by with_unfolding_all rfl)

theorem derivative_1229_9 : e1229.diff ⟨9, by decide⟩ = e14619 := (congrArg Expr.smartNeg derivative_1228_9).trans (by with_unfolding_all rfl)

theorem derivative_1230_9 : e1230.diff ⟨9, by decide⟩ = e14622 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_9) (congrArg (Expr.smartMul e1229) derivative_235_9)).trans (by with_unfolding_all rfl)

theorem derivative_1231_9 : e1231.diff ⟨9, by decide⟩ = e14623 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_9) (congrArg (Expr.smartMul e1230) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1232_9 : e1232.diff ⟨9, by decide⟩ = e14624 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_9) (congrArg (Expr.smartMul e1226) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1233_9 : e1233.diff ⟨9, by decide⟩ = e14625 := (congrArg₂ Expr.smartAdd derivative_1231_9 derivative_1232_9).trans (by with_unfolding_all rfl)

theorem derivative_1234_9 : e1234.diff ⟨9, by decide⟩ = e14628 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_9) (congrArg (Expr.smartMul e1233) derivative_115_9)).trans (by with_unfolding_all rfl)

theorem derivative_1235_9 : e1235.diff ⟨9, by decide⟩ = e14629 := (congrArg₂ Expr.smartAdd derivative_1223_9 derivative_1234_9).trans (by with_unfolding_all rfl)

theorem derivative_1236_9 : e1236.diff ⟨9, by decide⟩ = e14632 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_9) (congrArg (Expr.smartMul e1235) derivative_229_9)).trans (by with_unfolding_all rfl)

theorem derivative_1237_9 : e1237.diff ⟨9, by decide⟩ = e14635 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_9) (congrArg (Expr.smartMul e1236) derivative_122_9)).trans (by with_unfolding_all rfl)

theorem derivative_1238_9 : e1238.diff ⟨9, by decide⟩ = e14638 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_9) (congrArg (Expr.smartMul e1230) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_1239_9 : e1239.diff ⟨9, by decide⟩ = e14641 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_9) (congrArg (Expr.smartMul e1211) derivative_108_9)).trans (by with_unfolding_all rfl)

theorem derivative_1240_9 : e1240.diff ⟨9, by decide⟩ = e14642 := (congrArg₂ Expr.smartAdd derivative_1238_9 derivative_1239_9).trans (by with_unfolding_all rfl)

theorem derivative_1241_9 : e1241.diff ⟨9, by decide⟩ = e14645 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_9) (congrArg (Expr.smartMul e1240) derivative_124_9)).trans (by with_unfolding_all rfl)

theorem derivative_1242_9 : e1242.diff ⟨9, by decide⟩ = e14646 := (congrArg₂ Expr.smartAdd derivative_1237_9 derivative_1241_9).trans (by with_unfolding_all rfl)

theorem derivative_1243_9 : e1243.diff ⟨9, by decide⟩ = e14649 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_9) (congrArg (Expr.smartMul e1242) derivative_129_9)).trans (by with_unfolding_all rfl)

theorem derivative_1244_9 : e1244.diff ⟨9, by decide⟩ = e14650 := (congrArg₂ Expr.smartAdd derivative_1218_9 derivative_1243_9).trans (by with_unfolding_all rfl)

theorem derivative_1245_9 : e1245.diff ⟨9, by decide⟩ = e14653 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_9) (congrArg (Expr.smartMul e1233) derivative_238_9)).trans (by with_unfolding_all rfl)

theorem derivative_1246_9 : e1246.diff ⟨9, by decide⟩ = e14656 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_9) (congrArg (Expr.smartMul e1245) derivative_119_9)).trans (by with_unfolding_all rfl)

theorem derivative_1247_9 : e1247.diff ⟨9, by decide⟩ = e14657 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_9) (congrArg (Expr.smartMul e1226) derivative_101_9)).trans (by with_unfolding_all rfl)

theorem derivative_1248_9 : e1248.diff ⟨9, by decide⟩ = e14658 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_9) (congrArg (Expr.smartMul e1230) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_1249_9 : e1249.diff ⟨9, by decide⟩ = e14659 := (congrArg Expr.smartNeg derivative_1248_9).trans (by with_unfolding_all rfl)

theorem derivative_1250_9 : e1250.diff ⟨9, by decide⟩ = e14660 := (congrArg₂ Expr.smartAdd derivative_1247_9 derivative_1249_9).trans (by with_unfolding_all rfl)

theorem derivative_1251_9 : e1251.diff ⟨9, by decide⟩ = e14663 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_9) (congrArg (Expr.smartMul e1250) derivative_120_9)).trans (by with_unfolding_all rfl)

theorem derivative_1252_9 : e1252.diff ⟨9, by decide⟩ = e14664 := (congrArg₂ Expr.smartAdd derivative_1246_9 derivative_1251_9).trans (by with_unfolding_all rfl)

theorem derivative_1253_9 : e1253.diff ⟨9, by decide⟩ = e14665 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_9) (congrArg (Expr.smartMul e1252) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_1254_9 : e1254.diff ⟨9, by decide⟩ = e14666 := (congrArg₂ Expr.smartAdd derivative_1244_9 derivative_1253_9).trans (by with_unfolding_all rfl)

theorem derivative_1255_9 : e1255.diff ⟨9, by decide⟩ = e14669 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_9) (congrArg (Expr.smartMul e1252) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1256_9 : e1256.diff ⟨9, by decide⟩ = e14670 := (congrArg₂ Expr.smartAdd derivative_1255_9 derivative_1255_9).trans (by with_unfolding_all rfl)

theorem derivative_1257_9 : e1257.diff ⟨9, by decide⟩ = e14673 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_9) (congrArg (Expr.smartMul e1256) derivative_248_9)).trans (by with_unfolding_all rfl)

theorem derivative_1258_9 : e1258.diff ⟨9, by decide⟩ = e14676 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_9) (congrArg (Expr.smartMul e1257) derivative_246_9)).trans (by with_unfolding_all rfl)

theorem derivative_1259_9 : e1259.diff ⟨9, by decide⟩ = e14679 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_9) (congrArg (Expr.smartMul e1258) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_1260_9 : e1260.diff ⟨9, by decide⟩ = e14682 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_9) (congrArg (Expr.smartMul e1252) derivative_147_9)).trans (by with_unfolding_all rfl)

theorem derivative_1261_9 : e1261.diff ⟨9, by decide⟩ = e14683 := (congrArg₂ Expr.smartAdd derivative_1259_9 derivative_1260_9).trans (by with_unfolding_all rfl)

theorem derivative_1262_9 : e1262.diff ⟨9, by decide⟩ = e14686 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_9) (congrArg (Expr.smartMul e1261) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_1263_9 : e1263.diff ⟨9, by decide⟩ = e14687 := (congrArg₂ Expr.smartAdd derivative_1262_9 derivative_1262_9).trans (by with_unfolding_all rfl)

theorem derivative_1264_9 : e1264.diff ⟨9, by decide⟩ = e14688 := (congrArg Expr.smartNeg derivative_1263_9).trans (by with_unfolding_all rfl)

theorem derivative_1265_9 : e1265.diff ⟨9, by decide⟩ = e14691 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_9) (congrArg (Expr.smartMul e1264) derivative_243_9)).trans (by with_unfolding_all rfl)

theorem derivative_1266_9 : e1266.diff ⟨9, by decide⟩ = e14694 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_9) (congrArg (Expr.smartMul e1265) derivative_241_9)).trans (by with_unfolding_all rfl)

theorem derivative_1267_9 : e1267.diff ⟨9, by decide⟩ = e14697 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_9) (congrArg (Expr.smartMul e1266) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_1268_9 : e1268.diff ⟨9, by decide⟩ = e14698 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_9) (congrArg (Expr.smartMul e1261) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_1269_9 : e1269.diff ⟨9, by decide⟩ = e14701 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_9) (congrArg (Expr.smartMul e1268) derivative_184_9)).trans (by with_unfolding_all rfl)

theorem derivative_1270_9 : e1270.diff ⟨9, by decide⟩ = e14702 := (congrArg₂ Expr.smartAdd derivative_1267_9 derivative_1269_9).trans (by with_unfolding_all rfl)

theorem derivative_1271_9 : e1271.diff ⟨9, by decide⟩ = e14703 := (congrArg₂ Expr.smartAdd derivative_1254_9 derivative_1270_9).trans (by with_unfolding_all rfl)

theorem derivative_1272_9 : e1272.diff ⟨9, by decide⟩ = e14706 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_9) (congrArg (Expr.smartMul e1271) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1273_9 : e1273.diff ⟨9, by decide⟩ = e14707 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_9) (congrArg (Expr.smartMul e1265) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1274_9 : e1274.diff ⟨9, by decide⟩ = e14708 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_9) (congrArg (Expr.smartMul e1261) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1275_9 : e1275.diff ⟨9, by decide⟩ = e14709 := (congrArg Expr.smartNeg derivative_1274_9).trans (by with_unfolding_all rfl)

theorem derivative_1276_9 : e1276.diff ⟨9, by decide⟩ = e14710 := (congrArg₂ Expr.smartAdd derivative_1273_9 derivative_1275_9).trans (by with_unfolding_all rfl)

theorem derivative_1277_9 : e1277.diff ⟨9, by decide⟩ = e14713 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_9) (congrArg (Expr.smartMul e1276) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_1278_9 : e1278.diff ⟨9, by decide⟩ = e14714 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_9) (congrArg (Expr.smartMul e1261) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1279_9 : e1279.diff ⟨9, by decide⟩ = e14715 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_9) (congrArg (Expr.smartMul e1265) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1280_9 : e1280.diff ⟨9, by decide⟩ = e14716 := (congrArg₂ Expr.smartAdd derivative_1278_9 derivative_1279_9).trans (by with_unfolding_all rfl)

theorem derivative_1281_9 : e1281.diff ⟨9, by decide⟩ = e14719 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_9) (congrArg (Expr.smartMul e1280) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_1282_9 : e1282.diff ⟨9, by decide⟩ = e14720 := (congrArg₂ Expr.smartAdd derivative_1281_9 derivative_1281_9).trans (by with_unfolding_all rfl)

theorem derivative_1283_9 : e1283.diff ⟨9, by decide⟩ = e14721 := (congrArg Expr.smartNeg derivative_1282_9).trans (by with_unfolding_all rfl)

theorem derivative_1284_9 : e1284.diff ⟨9, by decide⟩ = e14724 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_9) (congrArg (Expr.smartMul e1283) derivative_257_9)).trans (by with_unfolding_all rfl)

theorem derivative_1285_9 : e1285.diff ⟨9, by decide⟩ = e14725 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_9) (congrArg (Expr.smartMul e1284) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1286_9 : e1286.diff ⟨9, by decide⟩ = e14726 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_9) (congrArg (Expr.smartMul e1280) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1287_9 : e1287.diff ⟨9, by decide⟩ = e14727 := (congrArg₂ Expr.smartAdd derivative_1285_9 derivative_1286_9).trans (by with_unfolding_all rfl)

theorem derivative_1288_9 : e1288.diff ⟨9, by decide⟩ = e14730 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_9) (congrArg (Expr.smartMul e1287) derivative_172_9)).trans (by with_unfolding_all rfl)

theorem derivative_1289_9 : e1289.diff ⟨9, by decide⟩ = e14731 := (congrArg₂ Expr.smartAdd derivative_1277_9 derivative_1288_9).trans (by with_unfolding_all rfl)

theorem derivative_1290_9 : e1290.diff ⟨9, by decide⟩ = e14734 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_9) (congrArg (Expr.smartMul e1289) derivative_251_9)).trans (by with_unfolding_all rfl)

theorem derivative_1291_9 : e1291.diff ⟨9, by decide⟩ = e14737 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_9) (congrArg (Expr.smartMul e1290) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_1292_9 : e1292.diff ⟨9, by decide⟩ = e14740 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_9) (congrArg (Expr.smartMul e1284) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_1293_9 : e1293.diff ⟨9, by decide⟩ = e14743 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_9) (congrArg (Expr.smartMul e1265) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_1294_9 : e1294.diff ⟨9, by decide⟩ = e14744 := (congrArg₂ Expr.smartAdd derivative_1292_9 derivative_1293_9).trans (by with_unfolding_all rfl)

theorem derivative_1295_9 : e1295.diff ⟨9, by decide⟩ = e14747 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_9) (congrArg (Expr.smartMul e1294) derivative_181_9)).trans (by with_unfolding_all rfl)

theorem derivative_1296_9 : e1296.diff ⟨9, by decide⟩ = e14748 := (congrArg₂ Expr.smartAdd derivative_1291_9 derivative_1295_9).trans (by with_unfolding_all rfl)

theorem derivative_1297_9 : e1297.diff ⟨9, by decide⟩ = e14751 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_9) (congrArg (Expr.smartMul e1296) derivative_186_9)).trans (by with_unfolding_all rfl)

theorem derivative_1298_9 : e1298.diff ⟨9, by decide⟩ = e14752 := (congrArg₂ Expr.smartAdd derivative_1272_9 derivative_1297_9).trans (by with_unfolding_all rfl)

theorem derivative_1299_9 : e1299.diff ⟨9, by decide⟩ = e14755 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_9) (congrArg (Expr.smartMul e1287) derivative_260_9)).trans (by with_unfolding_all rfl)

theorem derivative_1300_9 : e1300.diff ⟨9, by decide⟩ = e14758 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_9) (congrArg (Expr.smartMul e1299) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_1301_9 : e1301.diff ⟨9, by decide⟩ = e14759 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_9) (congrArg (Expr.smartMul e1280) derivative_158_9)).trans (by with_unfolding_all rfl)

theorem derivative_1302_9 : e1302.diff ⟨9, by decide⟩ = e14760 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_9) (congrArg (Expr.smartMul e1284) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_1303_9 : e1303.diff ⟨9, by decide⟩ = e14761 := (congrArg Expr.smartNeg derivative_1302_9).trans (by with_unfolding_all rfl)

theorem derivative_1304_9 : e1304.diff ⟨9, by decide⟩ = e14762 := (congrArg₂ Expr.smartAdd derivative_1301_9 derivative_1303_9).trans (by with_unfolding_all rfl)

theorem derivative_1305_9 : e1305.diff ⟨9, by decide⟩ = e14765 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_9) (congrArg (Expr.smartMul e1304) derivative_177_9)).trans (by with_unfolding_all rfl)

theorem derivative_1306_9 : e1306.diff ⟨9, by decide⟩ = e14766 := (congrArg₂ Expr.smartAdd derivative_1300_9 derivative_1305_9).trans (by with_unfolding_all rfl)

theorem derivative_1307_9 : e1307.diff ⟨9, by decide⟩ = e14767 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_9) (congrArg (Expr.smartMul e1306) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_1308_9 : e1308.diff ⟨9, by decide⟩ = e14768 := (congrArg₂ Expr.smartAdd derivative_1298_9 derivative_1307_9).trans (by with_unfolding_all rfl)

theorem derivative_194_10 : e194.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_10).trans (by with_unfolding_all rfl)

theorem derivative_1140_10 : e1140.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_194_10)).trans (by with_unfolding_all rfl)

theorem derivative_191_10 : e191.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_10) (congrArg (Expr.smartMul e6) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_192_10 : e192.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_10).trans (by with_unfolding_all rfl)

theorem derivative_193_10 : e193.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_10).trans (by with_unfolding_all rfl)

theorem derivative_1141_10 : e1141.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_10) (congrArg (Expr.smartMul e1140) derivative_193_10)).trans (by with_unfolding_all rfl)

theorem derivative_1142_10 : e1142.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_10) (congrArg (Expr.smartMul e1141) derivative_5_10)).trans (by with_unfolding_all rfl)

theorem derivative_1143_10 : e1143.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_10) (congrArg (Expr.smartMul e2) derivative_6_10)).trans (by with_unfolding_all rfl)

theorem derivative_1144_10 : e1144.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_10) (congrArg (Expr.smartMul e1143) derivative_7_10)).trans (by with_unfolding_all rfl)

theorem derivative_1145_10 : e1145.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_10 derivative_1144_10).trans (by with_unfolding_all rfl)

theorem derivative_1146_10 : e1146.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_10) (congrArg (Expr.smartMul e1145) derivative_10_10)).trans (by with_unfolding_all rfl)

theorem derivative_1147_10 : e1147.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_10) (congrArg (Expr.smartMul e1145) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1148_10 : e1148.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_10 derivative_1147_10).trans (by with_unfolding_all rfl)

theorem derivative_203_10 : e203.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_13_10)).trans (by with_unfolding_all rfl)

theorem derivative_204_10 : e204.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_10).trans (by with_unfolding_all rfl)

theorem derivative_1149_10 : e1149.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_10) (congrArg (Expr.smartMul e1148) derivative_204_10)).trans (by with_unfolding_all rfl)

theorem derivative_200_10 : e200.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_10) (congrArg (Expr.smartMul e30) derivative_30_10)).trans (by with_unfolding_all rfl)

theorem derivative_201_10 : e201.diff ⟨10, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_10).trans (by with_unfolding_all rfl)

theorem derivative_202_10 : e202.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_10).trans (by with_unfolding_all rfl)

theorem derivative_1150_10 : e1150.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_10) (congrArg (Expr.smartMul e1149) derivative_202_10)).trans (by with_unfolding_all rfl)

theorem derivative_1151_10 : e1151.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_10) (congrArg (Expr.smartMul e1150) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_1152_10 : e1152.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_10) (congrArg (Expr.smartMul e1145) derivative_31_10)).trans (by with_unfolding_all rfl)

theorem derivative_1153_10 : e1153.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_10 derivative_1152_10).trans (by with_unfolding_all rfl)

theorem derivative_1154_10 : e1154.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_10) (congrArg (Expr.smartMul e1153) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_1155_10 : e1155.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_10 derivative_1154_10).trans (by with_unfolding_all rfl)

theorem derivative_1156_10 : e1156.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_10).trans (by with_unfolding_all rfl)

theorem derivative_1157_10 : e1157.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_10) (congrArg (Expr.smartMul e1156) derivative_199_10)).trans (by with_unfolding_all rfl)

theorem derivative_1158_10 : e1158.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_10) (congrArg (Expr.smartMul e1157) derivative_197_10)).trans (by with_unfolding_all rfl)

theorem derivative_1159_10 : e1159.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_10) (congrArg (Expr.smartMul e1158) derivative_68_10)).trans (by with_unfolding_all rfl)

theorem derivative_1160_10 : e1160.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_10) (congrArg (Expr.smartMul e1153) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1161_10 : e1161.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_10) (congrArg (Expr.smartMul e1160) derivative_69_10)).trans (by with_unfolding_all rfl)

theorem derivative_1162_10 : e1162.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_10 derivative_1161_10).trans (by with_unfolding_all rfl)

theorem derivative_1163_10 : e1163.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_10 derivative_1162_10).trans (by with_unfolding_all rfl)

theorem derivative_1164_10 : e1164.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_10) (congrArg (Expr.smartMul e1163) derivative_66_10)).trans (by with_unfolding_all rfl)

theorem derivative_1165_10 : e1165.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_10) (congrArg (Expr.smartMul e1157) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1166_10 : e1166.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_10) (congrArg (Expr.smartMul e1153) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1167_10 : e1167.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_10).trans (by with_unfolding_all rfl)

theorem derivative_1168_10 : e1168.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_10 derivative_1167_10).trans (by with_unfolding_all rfl)

theorem derivative_1169_10 : e1169.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_10) (congrArg (Expr.smartMul e1168) derivative_52_10)).trans (by with_unfolding_all rfl)

theorem derivative_1170_10 : e1170.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_10) (congrArg (Expr.smartMul e1153) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1171_10 : e1171.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_10) (congrArg (Expr.smartMul e1157) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1172_10 : e1172.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_10 derivative_1171_10).trans (by with_unfolding_all rfl)

theorem derivative_1173_10 : e1173.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_10) (congrArg (Expr.smartMul e1172) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_1174_10 : e1174.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_10 derivative_1173_10).trans (by with_unfolding_all rfl)

theorem derivative_1175_10 : e1175.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_10).trans (by with_unfolding_all rfl)

theorem derivative_1176_10 : e1176.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_10) (congrArg (Expr.smartMul e1175) derivative_213_10)).trans (by with_unfolding_all rfl)

theorem derivative_1177_10 : e1177.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_10) (congrArg (Expr.smartMul e1176) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1178_10 : e1178.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_10) (congrArg (Expr.smartMul e1172) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1179_10 : e1179.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_10 derivative_1178_10).trans (by with_unfolding_all rfl)

theorem derivative_1180_10 : e1180.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_10) (congrArg (Expr.smartMul e1179) derivative_56_10)).trans (by with_unfolding_all rfl)

theorem derivative_1181_10 : e1181.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_10 derivative_1180_10).trans (by with_unfolding_all rfl)

theorem derivative_1182_10 : e1182.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_10) (congrArg (Expr.smartMul e1181) derivative_207_10)).trans (by with_unfolding_all rfl)

theorem derivative_1183_10 : e1183.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_10) (congrArg (Expr.smartMul e1182) derivative_63_10)).trans (by with_unfolding_all rfl)

theorem derivative_1184_10 : e1184.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_10) (congrArg (Expr.smartMul e1176) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_1185_10 : e1185.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_10) (congrArg (Expr.smartMul e1157) derivative_49_10)).trans (by with_unfolding_all rfl)

theorem derivative_1186_10 : e1186.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_10 derivative_1185_10).trans (by with_unfolding_all rfl)

theorem derivative_1187_10 : e1187.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_10) (congrArg (Expr.smartMul e1186) derivative_65_10)).trans (by with_unfolding_all rfl)

theorem derivative_1188_10 : e1188.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_10 derivative_1187_10).trans (by with_unfolding_all rfl)

theorem derivative_1189_10 : e1189.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_10) (congrArg (Expr.smartMul e1188) derivative_71_10)).trans (by with_unfolding_all rfl)

theorem derivative_1190_10 : e1190.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_10 derivative_1189_10).trans (by with_unfolding_all rfl)

theorem derivative_1191_10 : e1191.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_10) (congrArg (Expr.smartMul e1179) derivative_216_10)).trans (by with_unfolding_all rfl)

theorem derivative_1192_10 : e1192.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_10) (congrArg (Expr.smartMul e1191) derivative_60_10)).trans (by with_unfolding_all rfl)

theorem derivative_1193_10 : e1193.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_10) (congrArg (Expr.smartMul e1172) derivative_42_10)).trans (by with_unfolding_all rfl)

theorem derivative_1194_10 : e1194.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_10) (congrArg (Expr.smartMul e1176) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_1195_10 : e1195.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_10).trans (by with_unfolding_all rfl)

theorem derivative_1196_10 : e1196.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_10 derivative_1195_10).trans (by with_unfolding_all rfl)

theorem derivative_1197_10 : e1197.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_10) (congrArg (Expr.smartMul e1196) derivative_61_10)).trans (by with_unfolding_all rfl)

theorem derivative_1198_10 : e1198.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_10 derivative_1197_10).trans (by with_unfolding_all rfl)

theorem derivative_1199_10 : e1199.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_10) (congrArg (Expr.smartMul e1198) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1200_10 : e1200.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_10 derivative_1199_10).trans (by with_unfolding_all rfl)

theorem derivative_1201_10 : e1201.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_10) (congrArg (Expr.smartMul e1198) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1202_10 : e1202.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_10 derivative_1201_10).trans (by with_unfolding_all rfl)

theorem derivative_1203_10 : e1203.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_10) (congrArg (Expr.smartMul e1202) derivative_226_10)).trans (by with_unfolding_all rfl)

theorem derivative_1204_10 : e1204.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_10) (congrArg (Expr.smartMul e1203) derivative_224_10)).trans (by with_unfolding_all rfl)

theorem derivative_1205_10 : e1205.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_10) (congrArg (Expr.smartMul e1204) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_1206_10 : e1206.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_10) (congrArg (Expr.smartMul e1198) derivative_90_10)).trans (by with_unfolding_all rfl)

theorem derivative_1207_10 : e1207.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_10 derivative_1206_10).trans (by with_unfolding_all rfl)

theorem derivative_1208_10 : e1208.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_10) (congrArg (Expr.smartMul e1207) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_1209_10 : e1209.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_10 derivative_1208_10).trans (by with_unfolding_all rfl)

theorem derivative_1210_10 : e1210.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_10).trans (by with_unfolding_all rfl)

theorem derivative_1211_10 : e1211.diff ⟨10, by decide⟩ = e14769 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_10) (congrArg (Expr.smartMul e1210) derivative_221_10)).trans (by with_unfolding_all rfl)

theorem derivative_1212_10 : e1212.diff ⟨10, by decide⟩ = e14772 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_10) (congrArg (Expr.smartMul e1211) derivative_219_10)).trans (by with_unfolding_all rfl)

theorem derivative_1213_10 : e1213.diff ⟨10, by decide⟩ = e14773 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_10) (congrArg (Expr.smartMul e1212) derivative_126_10)).trans (by with_unfolding_all rfl)

theorem derivative_1214_10 : e1214.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_10) (congrArg (Expr.smartMul e1207) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1215_10 : e1215.diff ⟨10, by decide⟩ = e14774 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_10) (congrArg (Expr.smartMul e1214) derivative_127_10)).trans (by with_unfolding_all rfl)

theorem derivative_1216_10 : e1216.diff ⟨10, by decide⟩ = e14775 := (congrArg₂ Expr.smartAdd derivative_1213_10 derivative_1215_10).trans (by with_unfolding_all rfl)

theorem derivative_1217_10 : e1217.diff ⟨10, by decide⟩ = e14775 := (congrArg₂ Expr.smartAdd derivative_1200_10 derivative_1216_10).trans (by with_unfolding_all rfl)

theorem derivative_1218_10 : e1218.diff ⟨10, by decide⟩ = e14778 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_10) (congrArg (Expr.smartMul e1217) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1219_10 : e1219.diff ⟨10, by decide⟩ = e14779 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_10) (congrArg (Expr.smartMul e1211) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1220_10 : e1220.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_10) (congrArg (Expr.smartMul e1207) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1221_10 : e1221.diff ⟨10, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_10).trans (by with_unfolding_all rfl)

theorem derivative_1222_10 : e1222.diff ⟨10, by decide⟩ = e14779 := (congrArg₂ Expr.smartAdd derivative_1219_10 derivative_1221_10).trans (by with_unfolding_all rfl)

theorem derivative_1223_10 : e1223.diff ⟨10, by decide⟩ = e14782 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_10) (congrArg (Expr.smartMul e1222) derivative_111_10)).trans (by with_unfolding_all rfl)

theorem derivative_1224_10 : e1224.diff ⟨10, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_10) (congrArg (Expr.smartMul e1207) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1225_10 : e1225.diff ⟨10, by decide⟩ = e14783 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_10) (congrArg (Expr.smartMul e1211) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1226_10 : e1226.diff ⟨10, by decide⟩ = e14783 := (congrArg₂ Expr.smartAdd derivative_1224_10 derivative_1225_10).trans (by with_unfolding_all rfl)

theorem derivative_1227_10 : e1227.diff ⟨10, by decide⟩ = e14786 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_10) (congrArg (Expr.smartMul e1226) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_1228_10 : e1228.diff ⟨10, by decide⟩ = e14787 := (congrArg₂ Expr.smartAdd derivative_1227_10 derivative_1227_10).trans (by with_unfolding_all rfl)

theorem derivative_1229_10 : e1229.diff ⟨10, by decide⟩ = e14788 := (congrArg Expr.smartNeg derivative_1228_10).trans (by with_unfolding_all rfl)

theorem derivative_1230_10 : e1230.diff ⟨10, by decide⟩ = e14791 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_10) (congrArg (Expr.smartMul e1229) derivative_235_10)).trans (by with_unfolding_all rfl)

theorem derivative_1231_10 : e1231.diff ⟨10, by decide⟩ = e14792 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_10) (congrArg (Expr.smartMul e1230) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1232_10 : e1232.diff ⟨10, by decide⟩ = e14793 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_10) (congrArg (Expr.smartMul e1226) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1233_10 : e1233.diff ⟨10, by decide⟩ = e14794 := (congrArg₂ Expr.smartAdd derivative_1231_10 derivative_1232_10).trans (by with_unfolding_all rfl)

theorem derivative_1234_10 : e1234.diff ⟨10, by decide⟩ = e14797 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_10) (congrArg (Expr.smartMul e1233) derivative_115_10)).trans (by with_unfolding_all rfl)

theorem derivative_1235_10 : e1235.diff ⟨10, by decide⟩ = e14798 := (congrArg₂ Expr.smartAdd derivative_1223_10 derivative_1234_10).trans (by with_unfolding_all rfl)

theorem derivative_1236_10 : e1236.diff ⟨10, by decide⟩ = e14801 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_10) (congrArg (Expr.smartMul e1235) derivative_229_10)).trans (by with_unfolding_all rfl)

theorem derivative_1237_10 : e1237.diff ⟨10, by decide⟩ = e14804 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_10) (congrArg (Expr.smartMul e1236) derivative_122_10)).trans (by with_unfolding_all rfl)

theorem derivative_1238_10 : e1238.diff ⟨10, by decide⟩ = e14807 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_10) (congrArg (Expr.smartMul e1230) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_1239_10 : e1239.diff ⟨10, by decide⟩ = e14810 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_10) (congrArg (Expr.smartMul e1211) derivative_108_10)).trans (by with_unfolding_all rfl)

theorem derivative_1240_10 : e1240.diff ⟨10, by decide⟩ = e14811 := (congrArg₂ Expr.smartAdd derivative_1238_10 derivative_1239_10).trans (by with_unfolding_all rfl)

theorem derivative_1241_10 : e1241.diff ⟨10, by decide⟩ = e14814 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_10) (congrArg (Expr.smartMul e1240) derivative_124_10)).trans (by with_unfolding_all rfl)

theorem derivative_1242_10 : e1242.diff ⟨10, by decide⟩ = e14815 := (congrArg₂ Expr.smartAdd derivative_1237_10 derivative_1241_10).trans (by with_unfolding_all rfl)

theorem derivative_1243_10 : e1243.diff ⟨10, by decide⟩ = e14818 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_10) (congrArg (Expr.smartMul e1242) derivative_129_10)).trans (by with_unfolding_all rfl)

theorem derivative_1244_10 : e1244.diff ⟨10, by decide⟩ = e14819 := (congrArg₂ Expr.smartAdd derivative_1218_10 derivative_1243_10).trans (by with_unfolding_all rfl)

theorem derivative_1245_10 : e1245.diff ⟨10, by decide⟩ = e14822 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_10) (congrArg (Expr.smartMul e1233) derivative_238_10)).trans (by with_unfolding_all rfl)

theorem derivative_1246_10 : e1246.diff ⟨10, by decide⟩ = e14825 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_10) (congrArg (Expr.smartMul e1245) derivative_119_10)).trans (by with_unfolding_all rfl)

theorem derivative_1247_10 : e1247.diff ⟨10, by decide⟩ = e14826 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_10) (congrArg (Expr.smartMul e1226) derivative_101_10)).trans (by with_unfolding_all rfl)

theorem derivative_1248_10 : e1248.diff ⟨10, by decide⟩ = e14827 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_10) (congrArg (Expr.smartMul e1230) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_1249_10 : e1249.diff ⟨10, by decide⟩ = e14828 := (congrArg Expr.smartNeg derivative_1248_10).trans (by with_unfolding_all rfl)

theorem derivative_1250_10 : e1250.diff ⟨10, by decide⟩ = e14829 := (congrArg₂ Expr.smartAdd derivative_1247_10 derivative_1249_10).trans (by with_unfolding_all rfl)

theorem derivative_1251_10 : e1251.diff ⟨10, by decide⟩ = e14832 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_10) (congrArg (Expr.smartMul e1250) derivative_120_10)).trans (by with_unfolding_all rfl)

theorem derivative_1252_10 : e1252.diff ⟨10, by decide⟩ = e14833 := (congrArg₂ Expr.smartAdd derivative_1246_10 derivative_1251_10).trans (by with_unfolding_all rfl)

theorem derivative_1253_10 : e1253.diff ⟨10, by decide⟩ = e14834 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_10) (congrArg (Expr.smartMul e1252) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_1254_10 : e1254.diff ⟨10, by decide⟩ = e14835 := (congrArg₂ Expr.smartAdd derivative_1244_10 derivative_1253_10).trans (by with_unfolding_all rfl)

theorem derivative_1255_10 : e1255.diff ⟨10, by decide⟩ = e14838 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_10) (congrArg (Expr.smartMul e1252) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1256_10 : e1256.diff ⟨10, by decide⟩ = e14839 := (congrArg₂ Expr.smartAdd derivative_1255_10 derivative_1255_10).trans (by with_unfolding_all rfl)

theorem derivative_1257_10 : e1257.diff ⟨10, by decide⟩ = e14842 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_10) (congrArg (Expr.smartMul e1256) derivative_248_10)).trans (by with_unfolding_all rfl)

theorem derivative_1258_10 : e1258.diff ⟨10, by decide⟩ = e14845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_10) (congrArg (Expr.smartMul e1257) derivative_246_10)).trans (by with_unfolding_all rfl)

theorem derivative_1259_10 : e1259.diff ⟨10, by decide⟩ = e14848 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_10) (congrArg (Expr.smartMul e1258) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_1260_10 : e1260.diff ⟨10, by decide⟩ = e14851 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_10) (congrArg (Expr.smartMul e1252) derivative_147_10)).trans (by with_unfolding_all rfl)

theorem derivative_1261_10 : e1261.diff ⟨10, by decide⟩ = e14852 := (congrArg₂ Expr.smartAdd derivative_1259_10 derivative_1260_10).trans (by with_unfolding_all rfl)

theorem derivative_1262_10 : e1262.diff ⟨10, by decide⟩ = e14855 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_10) (congrArg (Expr.smartMul e1261) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_1263_10 : e1263.diff ⟨10, by decide⟩ = e14856 := (congrArg₂ Expr.smartAdd derivative_1262_10 derivative_1262_10).trans (by with_unfolding_all rfl)

theorem derivative_1264_10 : e1264.diff ⟨10, by decide⟩ = e14857 := (congrArg Expr.smartNeg derivative_1263_10).trans (by with_unfolding_all rfl)

theorem derivative_1265_10 : e1265.diff ⟨10, by decide⟩ = e14860 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_10) (congrArg (Expr.smartMul e1264) derivative_243_10)).trans (by with_unfolding_all rfl)

theorem derivative_1266_10 : e1266.diff ⟨10, by decide⟩ = e14863 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_10) (congrArg (Expr.smartMul e1265) derivative_241_10)).trans (by with_unfolding_all rfl)

theorem derivative_1267_10 : e1267.diff ⟨10, by decide⟩ = e14866 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_10) (congrArg (Expr.smartMul e1266) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_1268_10 : e1268.diff ⟨10, by decide⟩ = e14867 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_10) (congrArg (Expr.smartMul e1261) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_1269_10 : e1269.diff ⟨10, by decide⟩ = e14870 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_10) (congrArg (Expr.smartMul e1268) derivative_184_10)).trans (by with_unfolding_all rfl)

theorem derivative_1270_10 : e1270.diff ⟨10, by decide⟩ = e14871 := (congrArg₂ Expr.smartAdd derivative_1267_10 derivative_1269_10).trans (by with_unfolding_all rfl)

theorem derivative_1271_10 : e1271.diff ⟨10, by decide⟩ = e14872 := (congrArg₂ Expr.smartAdd derivative_1254_10 derivative_1270_10).trans (by with_unfolding_all rfl)

theorem derivative_1272_10 : e1272.diff ⟨10, by decide⟩ = e14875 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_10) (congrArg (Expr.smartMul e1271) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1273_10 : e1273.diff ⟨10, by decide⟩ = e14876 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_10) (congrArg (Expr.smartMul e1265) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1274_10 : e1274.diff ⟨10, by decide⟩ = e14877 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_10) (congrArg (Expr.smartMul e1261) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1275_10 : e1275.diff ⟨10, by decide⟩ = e14878 := (congrArg Expr.smartNeg derivative_1274_10).trans (by with_unfolding_all rfl)

theorem derivative_1276_10 : e1276.diff ⟨10, by decide⟩ = e14879 := (congrArg₂ Expr.smartAdd derivative_1273_10 derivative_1275_10).trans (by with_unfolding_all rfl)

theorem derivative_1277_10 : e1277.diff ⟨10, by decide⟩ = e14882 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_10) (congrArg (Expr.smartMul e1276) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_1278_10 : e1278.diff ⟨10, by decide⟩ = e14883 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_10) (congrArg (Expr.smartMul e1261) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1279_10 : e1279.diff ⟨10, by decide⟩ = e14884 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_10) (congrArg (Expr.smartMul e1265) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1280_10 : e1280.diff ⟨10, by decide⟩ = e14885 := (congrArg₂ Expr.smartAdd derivative_1278_10 derivative_1279_10).trans (by with_unfolding_all rfl)

theorem derivative_1281_10 : e1281.diff ⟨10, by decide⟩ = e14888 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_10) (congrArg (Expr.smartMul e1280) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_1282_10 : e1282.diff ⟨10, by decide⟩ = e14889 := (congrArg₂ Expr.smartAdd derivative_1281_10 derivative_1281_10).trans (by with_unfolding_all rfl)

theorem derivative_1283_10 : e1283.diff ⟨10, by decide⟩ = e14890 := (congrArg Expr.smartNeg derivative_1282_10).trans (by with_unfolding_all rfl)

theorem derivative_1284_10 : e1284.diff ⟨10, by decide⟩ = e14893 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_10) (congrArg (Expr.smartMul e1283) derivative_257_10)).trans (by with_unfolding_all rfl)

theorem derivative_1285_10 : e1285.diff ⟨10, by decide⟩ = e14894 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_10) (congrArg (Expr.smartMul e1284) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1286_10 : e1286.diff ⟨10, by decide⟩ = e14895 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_10) (congrArg (Expr.smartMul e1280) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1287_10 : e1287.diff ⟨10, by decide⟩ = e14896 := (congrArg₂ Expr.smartAdd derivative_1285_10 derivative_1286_10).trans (by with_unfolding_all rfl)

theorem derivative_1288_10 : e1288.diff ⟨10, by decide⟩ = e14899 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_10) (congrArg (Expr.smartMul e1287) derivative_172_10)).trans (by with_unfolding_all rfl)

theorem derivative_1289_10 : e1289.diff ⟨10, by decide⟩ = e14900 := (congrArg₂ Expr.smartAdd derivative_1277_10 derivative_1288_10).trans (by with_unfolding_all rfl)

theorem derivative_1290_10 : e1290.diff ⟨10, by decide⟩ = e14903 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_10) (congrArg (Expr.smartMul e1289) derivative_251_10)).trans (by with_unfolding_all rfl)

theorem derivative_1291_10 : e1291.diff ⟨10, by decide⟩ = e14906 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_10) (congrArg (Expr.smartMul e1290) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_1292_10 : e1292.diff ⟨10, by decide⟩ = e14909 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_10) (congrArg (Expr.smartMul e1284) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_1293_10 : e1293.diff ⟨10, by decide⟩ = e14912 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_10) (congrArg (Expr.smartMul e1265) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_1294_10 : e1294.diff ⟨10, by decide⟩ = e14913 := (congrArg₂ Expr.smartAdd derivative_1292_10 derivative_1293_10).trans (by with_unfolding_all rfl)

theorem derivative_1295_10 : e1295.diff ⟨10, by decide⟩ = e14916 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_10) (congrArg (Expr.smartMul e1294) derivative_181_10)).trans (by with_unfolding_all rfl)

theorem derivative_1296_10 : e1296.diff ⟨10, by decide⟩ = e14917 := (congrArg₂ Expr.smartAdd derivative_1291_10 derivative_1295_10).trans (by with_unfolding_all rfl)

theorem derivative_1297_10 : e1297.diff ⟨10, by decide⟩ = e14920 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_10) (congrArg (Expr.smartMul e1296) derivative_186_10)).trans (by with_unfolding_all rfl)

theorem derivative_1298_10 : e1298.diff ⟨10, by decide⟩ = e14921 := (congrArg₂ Expr.smartAdd derivative_1272_10 derivative_1297_10).trans (by with_unfolding_all rfl)

theorem derivative_1299_10 : e1299.diff ⟨10, by decide⟩ = e14924 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_10) (congrArg (Expr.smartMul e1287) derivative_260_10)).trans (by with_unfolding_all rfl)

theorem derivative_1300_10 : e1300.diff ⟨10, by decide⟩ = e14927 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_10) (congrArg (Expr.smartMul e1299) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_1301_10 : e1301.diff ⟨10, by decide⟩ = e14928 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_10) (congrArg (Expr.smartMul e1280) derivative_158_10)).trans (by with_unfolding_all rfl)

theorem derivative_1302_10 : e1302.diff ⟨10, by decide⟩ = e14929 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_10) (congrArg (Expr.smartMul e1284) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_1303_10 : e1303.diff ⟨10, by decide⟩ = e14930 := (congrArg Expr.smartNeg derivative_1302_10).trans (by with_unfolding_all rfl)

theorem derivative_1304_10 : e1304.diff ⟨10, by decide⟩ = e14931 := (congrArg₂ Expr.smartAdd derivative_1301_10 derivative_1303_10).trans (by with_unfolding_all rfl)

theorem derivative_1305_10 : e1305.diff ⟨10, by decide⟩ = e14934 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_10) (congrArg (Expr.smartMul e1304) derivative_177_10)).trans (by with_unfolding_all rfl)

theorem derivative_1306_10 : e1306.diff ⟨10, by decide⟩ = e14935 := (congrArg₂ Expr.smartAdd derivative_1300_10 derivative_1305_10).trans (by with_unfolding_all rfl)

theorem derivative_1307_10 : e1307.diff ⟨10, by decide⟩ = e14936 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_10) (congrArg (Expr.smartMul e1306) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_1308_10 : e1308.diff ⟨10, by decide⟩ = e14937 := (congrArg₂ Expr.smartAdd derivative_1298_10 derivative_1307_10).trans (by with_unfolding_all rfl)

theorem derivative_194_11 : e194.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_11).trans (by with_unfolding_all rfl)

theorem derivative_1140_11 : e1140.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_194_11)).trans (by with_unfolding_all rfl)

theorem derivative_191_11 : e191.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_11) (congrArg (Expr.smartMul e6) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_192_11 : e192.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_11).trans (by with_unfolding_all rfl)

theorem derivative_193_11 : e193.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_11).trans (by with_unfolding_all rfl)

theorem derivative_1141_11 : e1141.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_11) (congrArg (Expr.smartMul e1140) derivative_193_11)).trans (by with_unfolding_all rfl)

theorem derivative_1142_11 : e1142.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_11) (congrArg (Expr.smartMul e1141) derivative_5_11)).trans (by with_unfolding_all rfl)

theorem derivative_1143_11 : e1143.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_11) (congrArg (Expr.smartMul e2) derivative_6_11)).trans (by with_unfolding_all rfl)

theorem derivative_1144_11 : e1144.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_11) (congrArg (Expr.smartMul e1143) derivative_7_11)).trans (by with_unfolding_all rfl)

theorem derivative_1145_11 : e1145.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_11 derivative_1144_11).trans (by with_unfolding_all rfl)

theorem derivative_1146_11 : e1146.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_11) (congrArg (Expr.smartMul e1145) derivative_10_11)).trans (by with_unfolding_all rfl)

theorem derivative_1147_11 : e1147.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_11) (congrArg (Expr.smartMul e1145) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1148_11 : e1148.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_11 derivative_1147_11).trans (by with_unfolding_all rfl)

theorem derivative_203_11 : e203.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_13_11)).trans (by with_unfolding_all rfl)

theorem derivative_204_11 : e204.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_11).trans (by with_unfolding_all rfl)

theorem derivative_1149_11 : e1149.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_11) (congrArg (Expr.smartMul e1148) derivative_204_11)).trans (by with_unfolding_all rfl)

theorem derivative_200_11 : e200.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_11) (congrArg (Expr.smartMul e30) derivative_30_11)).trans (by with_unfolding_all rfl)

theorem derivative_201_11 : e201.diff ⟨11, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_11).trans (by with_unfolding_all rfl)

theorem derivative_202_11 : e202.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_11).trans (by with_unfolding_all rfl)

theorem derivative_1150_11 : e1150.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_11) (congrArg (Expr.smartMul e1149) derivative_202_11)).trans (by with_unfolding_all rfl)

theorem derivative_1151_11 : e1151.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_11) (congrArg (Expr.smartMul e1150) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_1152_11 : e1152.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_11) (congrArg (Expr.smartMul e1145) derivative_31_11)).trans (by with_unfolding_all rfl)

theorem derivative_1153_11 : e1153.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_11 derivative_1152_11).trans (by with_unfolding_all rfl)

theorem derivative_1154_11 : e1154.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_11) (congrArg (Expr.smartMul e1153) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_1155_11 : e1155.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_11 derivative_1154_11).trans (by with_unfolding_all rfl)

theorem derivative_1156_11 : e1156.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_11).trans (by with_unfolding_all rfl)

theorem derivative_1157_11 : e1157.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_11) (congrArg (Expr.smartMul e1156) derivative_199_11)).trans (by with_unfolding_all rfl)

theorem derivative_1158_11 : e1158.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_11) (congrArg (Expr.smartMul e1157) derivative_197_11)).trans (by with_unfolding_all rfl)

theorem derivative_1159_11 : e1159.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_11) (congrArg (Expr.smartMul e1158) derivative_68_11)).trans (by with_unfolding_all rfl)

theorem derivative_1160_11 : e1160.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_11) (congrArg (Expr.smartMul e1153) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1161_11 : e1161.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_11) (congrArg (Expr.smartMul e1160) derivative_69_11)).trans (by with_unfolding_all rfl)

theorem derivative_1162_11 : e1162.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_11 derivative_1161_11).trans (by with_unfolding_all rfl)

theorem derivative_1163_11 : e1163.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_11 derivative_1162_11).trans (by with_unfolding_all rfl)

theorem derivative_1164_11 : e1164.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_11) (congrArg (Expr.smartMul e1163) derivative_66_11)).trans (by with_unfolding_all rfl)

theorem derivative_1165_11 : e1165.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_11) (congrArg (Expr.smartMul e1157) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1166_11 : e1166.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_11) (congrArg (Expr.smartMul e1153) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1167_11 : e1167.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_11).trans (by with_unfolding_all rfl)

theorem derivative_1168_11 : e1168.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_11 derivative_1167_11).trans (by with_unfolding_all rfl)

theorem derivative_1169_11 : e1169.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_11) (congrArg (Expr.smartMul e1168) derivative_52_11)).trans (by with_unfolding_all rfl)

theorem derivative_1170_11 : e1170.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_11) (congrArg (Expr.smartMul e1153) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1171_11 : e1171.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_11) (congrArg (Expr.smartMul e1157) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1172_11 : e1172.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_11 derivative_1171_11).trans (by with_unfolding_all rfl)

theorem derivative_1173_11 : e1173.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_11) (congrArg (Expr.smartMul e1172) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_1174_11 : e1174.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_11 derivative_1173_11).trans (by with_unfolding_all rfl)

theorem derivative_1175_11 : e1175.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_11).trans (by with_unfolding_all rfl)

theorem derivative_1176_11 : e1176.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_11) (congrArg (Expr.smartMul e1175) derivative_213_11)).trans (by with_unfolding_all rfl)

theorem derivative_1177_11 : e1177.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_11) (congrArg (Expr.smartMul e1176) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1178_11 : e1178.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_11) (congrArg (Expr.smartMul e1172) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1179_11 : e1179.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_11 derivative_1178_11).trans (by with_unfolding_all rfl)

theorem derivative_1180_11 : e1180.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_11) (congrArg (Expr.smartMul e1179) derivative_56_11)).trans (by with_unfolding_all rfl)

theorem derivative_1181_11 : e1181.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_11 derivative_1180_11).trans (by with_unfolding_all rfl)

theorem derivative_1182_11 : e1182.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_11) (congrArg (Expr.smartMul e1181) derivative_207_11)).trans (by with_unfolding_all rfl)

theorem derivative_1183_11 : e1183.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_11) (congrArg (Expr.smartMul e1182) derivative_63_11)).trans (by with_unfolding_all rfl)

theorem derivative_1184_11 : e1184.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_11) (congrArg (Expr.smartMul e1176) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_1185_11 : e1185.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_11) (congrArg (Expr.smartMul e1157) derivative_49_11)).trans (by with_unfolding_all rfl)

theorem derivative_1186_11 : e1186.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_11 derivative_1185_11).trans (by with_unfolding_all rfl)

theorem derivative_1187_11 : e1187.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_11) (congrArg (Expr.smartMul e1186) derivative_65_11)).trans (by with_unfolding_all rfl)

theorem derivative_1188_11 : e1188.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_11 derivative_1187_11).trans (by with_unfolding_all rfl)

theorem derivative_1189_11 : e1189.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_11) (congrArg (Expr.smartMul e1188) derivative_71_11)).trans (by with_unfolding_all rfl)

theorem derivative_1190_11 : e1190.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_11 derivative_1189_11).trans (by with_unfolding_all rfl)

theorem derivative_1191_11 : e1191.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_11) (congrArg (Expr.smartMul e1179) derivative_216_11)).trans (by with_unfolding_all rfl)

theorem derivative_1192_11 : e1192.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_11) (congrArg (Expr.smartMul e1191) derivative_60_11)).trans (by with_unfolding_all rfl)

theorem derivative_1193_11 : e1193.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_11) (congrArg (Expr.smartMul e1172) derivative_42_11)).trans (by with_unfolding_all rfl)

theorem derivative_1194_11 : e1194.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_11) (congrArg (Expr.smartMul e1176) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_1195_11 : e1195.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_11).trans (by with_unfolding_all rfl)

theorem derivative_1196_11 : e1196.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_11 derivative_1195_11).trans (by with_unfolding_all rfl)

theorem derivative_1197_11 : e1197.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_11) (congrArg (Expr.smartMul e1196) derivative_61_11)).trans (by with_unfolding_all rfl)

theorem derivative_1198_11 : e1198.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_11 derivative_1197_11).trans (by with_unfolding_all rfl)

theorem derivative_1199_11 : e1199.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_11) (congrArg (Expr.smartMul e1198) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1200_11 : e1200.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_11 derivative_1199_11).trans (by with_unfolding_all rfl)

theorem derivative_1201_11 : e1201.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_11) (congrArg (Expr.smartMul e1198) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1202_11 : e1202.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_11 derivative_1201_11).trans (by with_unfolding_all rfl)

theorem derivative_1203_11 : e1203.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_11) (congrArg (Expr.smartMul e1202) derivative_226_11)).trans (by with_unfolding_all rfl)

theorem derivative_1204_11 : e1204.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_11) (congrArg (Expr.smartMul e1203) derivative_224_11)).trans (by with_unfolding_all rfl)

theorem derivative_1205_11 : e1205.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_11) (congrArg (Expr.smartMul e1204) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_1206_11 : e1206.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_11) (congrArg (Expr.smartMul e1198) derivative_90_11)).trans (by with_unfolding_all rfl)

theorem derivative_1207_11 : e1207.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_11 derivative_1206_11).trans (by with_unfolding_all rfl)

theorem derivative_1208_11 : e1208.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_11) (congrArg (Expr.smartMul e1207) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_1209_11 : e1209.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_11 derivative_1208_11).trans (by with_unfolding_all rfl)

theorem derivative_1210_11 : e1210.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_11).trans (by with_unfolding_all rfl)

theorem derivative_1211_11 : e1211.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_11) (congrArg (Expr.smartMul e1210) derivative_221_11)).trans (by with_unfolding_all rfl)

theorem derivative_1212_11 : e1212.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_11) (congrArg (Expr.smartMul e1211) derivative_219_11)).trans (by with_unfolding_all rfl)

theorem derivative_1213_11 : e1213.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_11) (congrArg (Expr.smartMul e1212) derivative_126_11)).trans (by with_unfolding_all rfl)

theorem derivative_1214_11 : e1214.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_11) (congrArg (Expr.smartMul e1207) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1215_11 : e1215.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_11) (congrArg (Expr.smartMul e1214) derivative_127_11)).trans (by with_unfolding_all rfl)

theorem derivative_1216_11 : e1216.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_11 derivative_1215_11).trans (by with_unfolding_all rfl)

theorem derivative_1217_11 : e1217.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_11 derivative_1216_11).trans (by with_unfolding_all rfl)

theorem derivative_1218_11 : e1218.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_11) (congrArg (Expr.smartMul e1217) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1219_11 : e1219.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_11) (congrArg (Expr.smartMul e1211) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1220_11 : e1220.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_11) (congrArg (Expr.smartMul e1207) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1221_11 : e1221.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_11).trans (by with_unfolding_all rfl)

theorem derivative_1222_11 : e1222.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_11 derivative_1221_11).trans (by with_unfolding_all rfl)

theorem derivative_1223_11 : e1223.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_11) (congrArg (Expr.smartMul e1222) derivative_111_11)).trans (by with_unfolding_all rfl)

theorem derivative_1224_11 : e1224.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_11) (congrArg (Expr.smartMul e1207) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1225_11 : e1225.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_11) (congrArg (Expr.smartMul e1211) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1226_11 : e1226.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_11 derivative_1225_11).trans (by with_unfolding_all rfl)

theorem derivative_1227_11 : e1227.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_11) (congrArg (Expr.smartMul e1226) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_1228_11 : e1228.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_11 derivative_1227_11).trans (by with_unfolding_all rfl)

theorem derivative_1229_11 : e1229.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_11).trans (by with_unfolding_all rfl)

theorem derivative_1230_11 : e1230.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_11) (congrArg (Expr.smartMul e1229) derivative_235_11)).trans (by with_unfolding_all rfl)

theorem derivative_1231_11 : e1231.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_11) (congrArg (Expr.smartMul e1230) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1232_11 : e1232.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_11) (congrArg (Expr.smartMul e1226) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1233_11 : e1233.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_11 derivative_1232_11).trans (by with_unfolding_all rfl)

theorem derivative_1234_11 : e1234.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_11) (congrArg (Expr.smartMul e1233) derivative_115_11)).trans (by with_unfolding_all rfl)

theorem derivative_1235_11 : e1235.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_11 derivative_1234_11).trans (by with_unfolding_all rfl)

theorem derivative_1236_11 : e1236.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_11) (congrArg (Expr.smartMul e1235) derivative_229_11)).trans (by with_unfolding_all rfl)

theorem derivative_1237_11 : e1237.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_11) (congrArg (Expr.smartMul e1236) derivative_122_11)).trans (by with_unfolding_all rfl)

theorem derivative_1238_11 : e1238.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_11) (congrArg (Expr.smartMul e1230) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_1239_11 : e1239.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_11) (congrArg (Expr.smartMul e1211) derivative_108_11)).trans (by with_unfolding_all rfl)

theorem derivative_1240_11 : e1240.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_11 derivative_1239_11).trans (by with_unfolding_all rfl)

theorem derivative_1241_11 : e1241.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_11) (congrArg (Expr.smartMul e1240) derivative_124_11)).trans (by with_unfolding_all rfl)

theorem derivative_1242_11 : e1242.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_11 derivative_1241_11).trans (by with_unfolding_all rfl)

theorem derivative_1243_11 : e1243.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_11) (congrArg (Expr.smartMul e1242) derivative_129_11)).trans (by with_unfolding_all rfl)

theorem derivative_1244_11 : e1244.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_11 derivative_1243_11).trans (by with_unfolding_all rfl)

theorem derivative_1245_11 : e1245.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_11) (congrArg (Expr.smartMul e1233) derivative_238_11)).trans (by with_unfolding_all rfl)

theorem derivative_1246_11 : e1246.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_11) (congrArg (Expr.smartMul e1245) derivative_119_11)).trans (by with_unfolding_all rfl)

theorem derivative_1247_11 : e1247.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_11) (congrArg (Expr.smartMul e1226) derivative_101_11)).trans (by with_unfolding_all rfl)

theorem derivative_1248_11 : e1248.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_11) (congrArg (Expr.smartMul e1230) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_1249_11 : e1249.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_11).trans (by with_unfolding_all rfl)

theorem derivative_1250_11 : e1250.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_11 derivative_1249_11).trans (by with_unfolding_all rfl)

theorem derivative_1251_11 : e1251.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_11) (congrArg (Expr.smartMul e1250) derivative_120_11)).trans (by with_unfolding_all rfl)

theorem derivative_1252_11 : e1252.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_11 derivative_1251_11).trans (by with_unfolding_all rfl)

theorem derivative_1253_11 : e1253.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_11) (congrArg (Expr.smartMul e1252) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_1254_11 : e1254.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_11 derivative_1253_11).trans (by with_unfolding_all rfl)

theorem derivative_1255_11 : e1255.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_11) (congrArg (Expr.smartMul e1252) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1256_11 : e1256.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_11 derivative_1255_11).trans (by with_unfolding_all rfl)

theorem derivative_1257_11 : e1257.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_11) (congrArg (Expr.smartMul e1256) derivative_248_11)).trans (by with_unfolding_all rfl)

theorem derivative_1258_11 : e1258.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_11) (congrArg (Expr.smartMul e1257) derivative_246_11)).trans (by with_unfolding_all rfl)

theorem derivative_1259_11 : e1259.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_11) (congrArg (Expr.smartMul e1258) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_1260_11 : e1260.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_11) (congrArg (Expr.smartMul e1252) derivative_147_11)).trans (by with_unfolding_all rfl)

theorem derivative_1261_11 : e1261.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_11 derivative_1260_11).trans (by with_unfolding_all rfl)

theorem derivative_1262_11 : e1262.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_11) (congrArg (Expr.smartMul e1261) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_1263_11 : e1263.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_11 derivative_1262_11).trans (by with_unfolding_all rfl)

theorem derivative_1264_11 : e1264.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_11).trans (by with_unfolding_all rfl)

theorem derivative_1265_11 : e1265.diff ⟨11, by decide⟩ = e14938 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_11) (congrArg (Expr.smartMul e1264) derivative_243_11)).trans (by with_unfolding_all rfl)

theorem derivative_1266_11 : e1266.diff ⟨11, by decide⟩ = e14941 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_11) (congrArg (Expr.smartMul e1265) derivative_241_11)).trans (by with_unfolding_all rfl)

theorem derivative_1267_11 : e1267.diff ⟨11, by decide⟩ = e14942 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_11) (congrArg (Expr.smartMul e1266) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_1268_11 : e1268.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_11) (congrArg (Expr.smartMul e1261) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_1269_11 : e1269.diff ⟨11, by decide⟩ = e14943 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_11) (congrArg (Expr.smartMul e1268) derivative_184_11)).trans (by with_unfolding_all rfl)

theorem derivative_1270_11 : e1270.diff ⟨11, by decide⟩ = e14944 := (congrArg₂ Expr.smartAdd derivative_1267_11 derivative_1269_11).trans (by with_unfolding_all rfl)

theorem derivative_1271_11 : e1271.diff ⟨11, by decide⟩ = e14944 := (congrArg₂ Expr.smartAdd derivative_1254_11 derivative_1270_11).trans (by with_unfolding_all rfl)

theorem derivative_1272_11 : e1272.diff ⟨11, by decide⟩ = e14947 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_11) (congrArg (Expr.smartMul e1271) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1273_11 : e1273.diff ⟨11, by decide⟩ = e14948 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_11) (congrArg (Expr.smartMul e1265) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1274_11 : e1274.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_11) (congrArg (Expr.smartMul e1261) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1275_11 : e1275.diff ⟨11, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_11).trans (by with_unfolding_all rfl)

theorem derivative_1276_11 : e1276.diff ⟨11, by decide⟩ = e14948 := (congrArg₂ Expr.smartAdd derivative_1273_11 derivative_1275_11).trans (by with_unfolding_all rfl)

theorem derivative_1277_11 : e1277.diff ⟨11, by decide⟩ = e14951 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_11) (congrArg (Expr.smartMul e1276) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_1278_11 : e1278.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_11) (congrArg (Expr.smartMul e1261) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1279_11 : e1279.diff ⟨11, by decide⟩ = e14952 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_11) (congrArg (Expr.smartMul e1265) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1280_11 : e1280.diff ⟨11, by decide⟩ = e14952 := (congrArg₂ Expr.smartAdd derivative_1278_11 derivative_1279_11).trans (by with_unfolding_all rfl)

theorem derivative_1281_11 : e1281.diff ⟨11, by decide⟩ = e14955 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_11) (congrArg (Expr.smartMul e1280) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_1282_11 : e1282.diff ⟨11, by decide⟩ = e14956 := (congrArg₂ Expr.smartAdd derivative_1281_11 derivative_1281_11).trans (by with_unfolding_all rfl)

theorem derivative_1283_11 : e1283.diff ⟨11, by decide⟩ = e14957 := (congrArg Expr.smartNeg derivative_1282_11).trans (by with_unfolding_all rfl)

theorem derivative_1284_11 : e1284.diff ⟨11, by decide⟩ = e14960 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_11) (congrArg (Expr.smartMul e1283) derivative_257_11)).trans (by with_unfolding_all rfl)

theorem derivative_1285_11 : e1285.diff ⟨11, by decide⟩ = e14961 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_11) (congrArg (Expr.smartMul e1284) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1286_11 : e1286.diff ⟨11, by decide⟩ = e14962 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_11) (congrArg (Expr.smartMul e1280) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1287_11 : e1287.diff ⟨11, by decide⟩ = e14963 := (congrArg₂ Expr.smartAdd derivative_1285_11 derivative_1286_11).trans (by with_unfolding_all rfl)

theorem derivative_1288_11 : e1288.diff ⟨11, by decide⟩ = e14966 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_11) (congrArg (Expr.smartMul e1287) derivative_172_11)).trans (by with_unfolding_all rfl)

theorem derivative_1289_11 : e1289.diff ⟨11, by decide⟩ = e14967 := (congrArg₂ Expr.smartAdd derivative_1277_11 derivative_1288_11).trans (by with_unfolding_all rfl)

theorem derivative_1290_11 : e1290.diff ⟨11, by decide⟩ = e14970 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_11) (congrArg (Expr.smartMul e1289) derivative_251_11)).trans (by with_unfolding_all rfl)

theorem derivative_1291_11 : e1291.diff ⟨11, by decide⟩ = e14973 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_11) (congrArg (Expr.smartMul e1290) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_1292_11 : e1292.diff ⟨11, by decide⟩ = e14976 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_11) (congrArg (Expr.smartMul e1284) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_1293_11 : e1293.diff ⟨11, by decide⟩ = e14979 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_11) (congrArg (Expr.smartMul e1265) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_1294_11 : e1294.diff ⟨11, by decide⟩ = e14980 := (congrArg₂ Expr.smartAdd derivative_1292_11 derivative_1293_11).trans (by with_unfolding_all rfl)

theorem derivative_1295_11 : e1295.diff ⟨11, by decide⟩ = e14983 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_11) (congrArg (Expr.smartMul e1294) derivative_181_11)).trans (by with_unfolding_all rfl)

theorem derivative_1296_11 : e1296.diff ⟨11, by decide⟩ = e14984 := (congrArg₂ Expr.smartAdd derivative_1291_11 derivative_1295_11).trans (by with_unfolding_all rfl)

theorem derivative_1297_11 : e1297.diff ⟨11, by decide⟩ = e14987 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_11) (congrArg (Expr.smartMul e1296) derivative_186_11)).trans (by with_unfolding_all rfl)

theorem derivative_1298_11 : e1298.diff ⟨11, by decide⟩ = e14988 := (congrArg₂ Expr.smartAdd derivative_1272_11 derivative_1297_11).trans (by with_unfolding_all rfl)

theorem derivative_1299_11 : e1299.diff ⟨11, by decide⟩ = e14991 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_11) (congrArg (Expr.smartMul e1287) derivative_260_11)).trans (by with_unfolding_all rfl)

theorem derivative_1300_11 : e1300.diff ⟨11, by decide⟩ = e14994 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_11) (congrArg (Expr.smartMul e1299) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_1301_11 : e1301.diff ⟨11, by decide⟩ = e14995 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_11) (congrArg (Expr.smartMul e1280) derivative_158_11)).trans (by with_unfolding_all rfl)

theorem derivative_1302_11 : e1302.diff ⟨11, by decide⟩ = e14996 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_11) (congrArg (Expr.smartMul e1284) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_1303_11 : e1303.diff ⟨11, by decide⟩ = e14997 := (congrArg Expr.smartNeg derivative_1302_11).trans (by with_unfolding_all rfl)

theorem derivative_1304_11 : e1304.diff ⟨11, by decide⟩ = e14998 := (congrArg₂ Expr.smartAdd derivative_1301_11 derivative_1303_11).trans (by with_unfolding_all rfl)

theorem derivative_1305_11 : e1305.diff ⟨11, by decide⟩ = e15001 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_11) (congrArg (Expr.smartMul e1304) derivative_177_11)).trans (by with_unfolding_all rfl)

theorem derivative_1306_11 : e1306.diff ⟨11, by decide⟩ = e15002 := (congrArg₂ Expr.smartAdd derivative_1300_11 derivative_1305_11).trans (by with_unfolding_all rfl)

theorem derivative_1307_11 : e1307.diff ⟨11, by decide⟩ = e15003 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_11) (congrArg (Expr.smartMul e1306) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_1308_11 : e1308.diff ⟨11, by decide⟩ = e15004 := (congrArg₂ Expr.smartAdd derivative_1298_11 derivative_1307_11).trans (by with_unfolding_all rfl)

theorem derivative_194_12 : e194.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_12).trans (by with_unfolding_all rfl)

theorem derivative_1140_12 : e1140.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_194_12)).trans (by with_unfolding_all rfl)

theorem derivative_191_12 : e191.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_12) (congrArg (Expr.smartMul e6) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_192_12 : e192.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_12).trans (by with_unfolding_all rfl)

theorem derivative_193_12 : e193.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_12).trans (by with_unfolding_all rfl)

theorem derivative_1141_12 : e1141.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_12) (congrArg (Expr.smartMul e1140) derivative_193_12)).trans (by with_unfolding_all rfl)

theorem derivative_1142_12 : e1142.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_12) (congrArg (Expr.smartMul e1141) derivative_5_12)).trans (by with_unfolding_all rfl)

theorem derivative_1143_12 : e1143.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_12) (congrArg (Expr.smartMul e2) derivative_6_12)).trans (by with_unfolding_all rfl)

theorem derivative_1144_12 : e1144.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_12) (congrArg (Expr.smartMul e1143) derivative_7_12)).trans (by with_unfolding_all rfl)

theorem derivative_1145_12 : e1145.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_12 derivative_1144_12).trans (by with_unfolding_all rfl)

theorem derivative_1146_12 : e1146.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_12) (congrArg (Expr.smartMul e1145) derivative_10_12)).trans (by with_unfolding_all rfl)

theorem derivative_1147_12 : e1147.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_12) (congrArg (Expr.smartMul e1145) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1148_12 : e1148.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_12 derivative_1147_12).trans (by with_unfolding_all rfl)

theorem derivative_203_12 : e203.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_13_12)).trans (by with_unfolding_all rfl)

theorem derivative_204_12 : e204.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_12).trans (by with_unfolding_all rfl)

theorem derivative_1149_12 : e1149.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_12) (congrArg (Expr.smartMul e1148) derivative_204_12)).trans (by with_unfolding_all rfl)

theorem derivative_200_12 : e200.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_12) (congrArg (Expr.smartMul e30) derivative_30_12)).trans (by with_unfolding_all rfl)

theorem derivative_201_12 : e201.diff ⟨12, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_12).trans (by with_unfolding_all rfl)

theorem derivative_202_12 : e202.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_12).trans (by with_unfolding_all rfl)

theorem derivative_1150_12 : e1150.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_12) (congrArg (Expr.smartMul e1149) derivative_202_12)).trans (by with_unfolding_all rfl)

theorem derivative_1151_12 : e1151.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_12) (congrArg (Expr.smartMul e1150) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_1152_12 : e1152.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_12) (congrArg (Expr.smartMul e1145) derivative_31_12)).trans (by with_unfolding_all rfl)

theorem derivative_1153_12 : e1153.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_12 derivative_1152_12).trans (by with_unfolding_all rfl)

theorem derivative_1154_12 : e1154.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_12) (congrArg (Expr.smartMul e1153) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_1155_12 : e1155.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_12 derivative_1154_12).trans (by with_unfolding_all rfl)

theorem derivative_1156_12 : e1156.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_12).trans (by with_unfolding_all rfl)

theorem derivative_1157_12 : e1157.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_12) (congrArg (Expr.smartMul e1156) derivative_199_12)).trans (by with_unfolding_all rfl)

theorem derivative_1158_12 : e1158.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_12) (congrArg (Expr.smartMul e1157) derivative_197_12)).trans (by with_unfolding_all rfl)

theorem derivative_1159_12 : e1159.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_12) (congrArg (Expr.smartMul e1158) derivative_68_12)).trans (by with_unfolding_all rfl)

theorem derivative_1160_12 : e1160.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_12) (congrArg (Expr.smartMul e1153) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1161_12 : e1161.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_12) (congrArg (Expr.smartMul e1160) derivative_69_12)).trans (by with_unfolding_all rfl)

theorem derivative_1162_12 : e1162.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_12 derivative_1161_12).trans (by with_unfolding_all rfl)

theorem derivative_1163_12 : e1163.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_12 derivative_1162_12).trans (by with_unfolding_all rfl)

theorem derivative_1164_12 : e1164.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_12) (congrArg (Expr.smartMul e1163) derivative_66_12)).trans (by with_unfolding_all rfl)

theorem derivative_1165_12 : e1165.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_12) (congrArg (Expr.smartMul e1157) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1166_12 : e1166.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_12) (congrArg (Expr.smartMul e1153) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1167_12 : e1167.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_12).trans (by with_unfolding_all rfl)

theorem derivative_1168_12 : e1168.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_12 derivative_1167_12).trans (by with_unfolding_all rfl)

theorem derivative_1169_12 : e1169.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_12) (congrArg (Expr.smartMul e1168) derivative_52_12)).trans (by with_unfolding_all rfl)

theorem derivative_1170_12 : e1170.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_12) (congrArg (Expr.smartMul e1153) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1171_12 : e1171.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_12) (congrArg (Expr.smartMul e1157) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1172_12 : e1172.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_12 derivative_1171_12).trans (by with_unfolding_all rfl)

theorem derivative_1173_12 : e1173.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_12) (congrArg (Expr.smartMul e1172) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_1174_12 : e1174.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_12 derivative_1173_12).trans (by with_unfolding_all rfl)

theorem derivative_1175_12 : e1175.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_12).trans (by with_unfolding_all rfl)

theorem derivative_1176_12 : e1176.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_12) (congrArg (Expr.smartMul e1175) derivative_213_12)).trans (by with_unfolding_all rfl)

theorem derivative_1177_12 : e1177.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_12) (congrArg (Expr.smartMul e1176) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1178_12 : e1178.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_12) (congrArg (Expr.smartMul e1172) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1179_12 : e1179.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_12 derivative_1178_12).trans (by with_unfolding_all rfl)

theorem derivative_1180_12 : e1180.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_12) (congrArg (Expr.smartMul e1179) derivative_56_12)).trans (by with_unfolding_all rfl)

theorem derivative_1181_12 : e1181.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_12 derivative_1180_12).trans (by with_unfolding_all rfl)

theorem derivative_1182_12 : e1182.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_12) (congrArg (Expr.smartMul e1181) derivative_207_12)).trans (by with_unfolding_all rfl)

theorem derivative_1183_12 : e1183.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_12) (congrArg (Expr.smartMul e1182) derivative_63_12)).trans (by with_unfolding_all rfl)

theorem derivative_1184_12 : e1184.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_12) (congrArg (Expr.smartMul e1176) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_1185_12 : e1185.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_12) (congrArg (Expr.smartMul e1157) derivative_49_12)).trans (by with_unfolding_all rfl)

theorem derivative_1186_12 : e1186.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_12 derivative_1185_12).trans (by with_unfolding_all rfl)

theorem derivative_1187_12 : e1187.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_12) (congrArg (Expr.smartMul e1186) derivative_65_12)).trans (by with_unfolding_all rfl)

theorem derivative_1188_12 : e1188.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_12 derivative_1187_12).trans (by with_unfolding_all rfl)

theorem derivative_1189_12 : e1189.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_12) (congrArg (Expr.smartMul e1188) derivative_71_12)).trans (by with_unfolding_all rfl)

theorem derivative_1190_12 : e1190.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_12 derivative_1189_12).trans (by with_unfolding_all rfl)

theorem derivative_1191_12 : e1191.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_12) (congrArg (Expr.smartMul e1179) derivative_216_12)).trans (by with_unfolding_all rfl)

theorem derivative_1192_12 : e1192.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_12) (congrArg (Expr.smartMul e1191) derivative_60_12)).trans (by with_unfolding_all rfl)

theorem derivative_1193_12 : e1193.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_12) (congrArg (Expr.smartMul e1172) derivative_42_12)).trans (by with_unfolding_all rfl)

theorem derivative_1194_12 : e1194.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_12) (congrArg (Expr.smartMul e1176) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_1195_12 : e1195.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_12).trans (by with_unfolding_all rfl)

theorem derivative_1196_12 : e1196.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_12 derivative_1195_12).trans (by with_unfolding_all rfl)

theorem derivative_1197_12 : e1197.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_12) (congrArg (Expr.smartMul e1196) derivative_61_12)).trans (by with_unfolding_all rfl)

theorem derivative_1198_12 : e1198.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_12 derivative_1197_12).trans (by with_unfolding_all rfl)

theorem derivative_1199_12 : e1199.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_12) (congrArg (Expr.smartMul e1198) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1200_12 : e1200.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_12 derivative_1199_12).trans (by with_unfolding_all rfl)

theorem derivative_1201_12 : e1201.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_12) (congrArg (Expr.smartMul e1198) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1202_12 : e1202.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_12 derivative_1201_12).trans (by with_unfolding_all rfl)

theorem derivative_1203_12 : e1203.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_12) (congrArg (Expr.smartMul e1202) derivative_226_12)).trans (by with_unfolding_all rfl)

theorem derivative_1204_12 : e1204.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_12) (congrArg (Expr.smartMul e1203) derivative_224_12)).trans (by with_unfolding_all rfl)

theorem derivative_1205_12 : e1205.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_12) (congrArg (Expr.smartMul e1204) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_1206_12 : e1206.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_12) (congrArg (Expr.smartMul e1198) derivative_90_12)).trans (by with_unfolding_all rfl)

theorem derivative_1207_12 : e1207.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_12 derivative_1206_12).trans (by with_unfolding_all rfl)

theorem derivative_1208_12 : e1208.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_12) (congrArg (Expr.smartMul e1207) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_1209_12 : e1209.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_12 derivative_1208_12).trans (by with_unfolding_all rfl)

theorem derivative_1210_12 : e1210.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_12).trans (by with_unfolding_all rfl)

theorem derivative_1211_12 : e1211.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_12) (congrArg (Expr.smartMul e1210) derivative_221_12)).trans (by with_unfolding_all rfl)

theorem derivative_1212_12 : e1212.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_12) (congrArg (Expr.smartMul e1211) derivative_219_12)).trans (by with_unfolding_all rfl)

theorem derivative_1213_12 : e1213.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_12) (congrArg (Expr.smartMul e1212) derivative_126_12)).trans (by with_unfolding_all rfl)

theorem derivative_1214_12 : e1214.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_12) (congrArg (Expr.smartMul e1207) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1215_12 : e1215.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_12) (congrArg (Expr.smartMul e1214) derivative_127_12)).trans (by with_unfolding_all rfl)

theorem derivative_1216_12 : e1216.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_12 derivative_1215_12).trans (by with_unfolding_all rfl)

theorem derivative_1217_12 : e1217.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_12 derivative_1216_12).trans (by with_unfolding_all rfl)

theorem derivative_1218_12 : e1218.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_12) (congrArg (Expr.smartMul e1217) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1219_12 : e1219.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_12) (congrArg (Expr.smartMul e1211) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1220_12 : e1220.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_12) (congrArg (Expr.smartMul e1207) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1221_12 : e1221.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_12).trans (by with_unfolding_all rfl)

theorem derivative_1222_12 : e1222.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_12 derivative_1221_12).trans (by with_unfolding_all rfl)

theorem derivative_1223_12 : e1223.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_12) (congrArg (Expr.smartMul e1222) derivative_111_12)).trans (by with_unfolding_all rfl)

theorem derivative_1224_12 : e1224.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_12) (congrArg (Expr.smartMul e1207) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1225_12 : e1225.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_12) (congrArg (Expr.smartMul e1211) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1226_12 : e1226.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_12 derivative_1225_12).trans (by with_unfolding_all rfl)

theorem derivative_1227_12 : e1227.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_12) (congrArg (Expr.smartMul e1226) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_1228_12 : e1228.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_12 derivative_1227_12).trans (by with_unfolding_all rfl)

theorem derivative_1229_12 : e1229.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_12).trans (by with_unfolding_all rfl)

theorem derivative_1230_12 : e1230.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_12) (congrArg (Expr.smartMul e1229) derivative_235_12)).trans (by with_unfolding_all rfl)

theorem derivative_1231_12 : e1231.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_12) (congrArg (Expr.smartMul e1230) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1232_12 : e1232.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_12) (congrArg (Expr.smartMul e1226) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1233_12 : e1233.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_12 derivative_1232_12).trans (by with_unfolding_all rfl)

theorem derivative_1234_12 : e1234.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_12) (congrArg (Expr.smartMul e1233) derivative_115_12)).trans (by with_unfolding_all rfl)

theorem derivative_1235_12 : e1235.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_12 derivative_1234_12).trans (by with_unfolding_all rfl)

theorem derivative_1236_12 : e1236.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_12) (congrArg (Expr.smartMul e1235) derivative_229_12)).trans (by with_unfolding_all rfl)

theorem derivative_1237_12 : e1237.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_12) (congrArg (Expr.smartMul e1236) derivative_122_12)).trans (by with_unfolding_all rfl)

theorem derivative_1238_12 : e1238.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_12) (congrArg (Expr.smartMul e1230) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_1239_12 : e1239.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_12) (congrArg (Expr.smartMul e1211) derivative_108_12)).trans (by with_unfolding_all rfl)

theorem derivative_1240_12 : e1240.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_12 derivative_1239_12).trans (by with_unfolding_all rfl)

theorem derivative_1241_12 : e1241.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_12) (congrArg (Expr.smartMul e1240) derivative_124_12)).trans (by with_unfolding_all rfl)

theorem derivative_1242_12 : e1242.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_12 derivative_1241_12).trans (by with_unfolding_all rfl)

theorem derivative_1243_12 : e1243.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_12) (congrArg (Expr.smartMul e1242) derivative_129_12)).trans (by with_unfolding_all rfl)

theorem derivative_1244_12 : e1244.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_12 derivative_1243_12).trans (by with_unfolding_all rfl)

theorem derivative_1245_12 : e1245.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_12) (congrArg (Expr.smartMul e1233) derivative_238_12)).trans (by with_unfolding_all rfl)

theorem derivative_1246_12 : e1246.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_12) (congrArg (Expr.smartMul e1245) derivative_119_12)).trans (by with_unfolding_all rfl)

theorem derivative_1247_12 : e1247.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_12) (congrArg (Expr.smartMul e1226) derivative_101_12)).trans (by with_unfolding_all rfl)

theorem derivative_1248_12 : e1248.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_12) (congrArg (Expr.smartMul e1230) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_1249_12 : e1249.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_12).trans (by with_unfolding_all rfl)

theorem derivative_1250_12 : e1250.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_12 derivative_1249_12).trans (by with_unfolding_all rfl)

theorem derivative_1251_12 : e1251.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_12) (congrArg (Expr.smartMul e1250) derivative_120_12)).trans (by with_unfolding_all rfl)

theorem derivative_1252_12 : e1252.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_12 derivative_1251_12).trans (by with_unfolding_all rfl)

theorem derivative_1253_12 : e1253.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_12) (congrArg (Expr.smartMul e1252) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_1254_12 : e1254.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_12 derivative_1253_12).trans (by with_unfolding_all rfl)

theorem derivative_1255_12 : e1255.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_12) (congrArg (Expr.smartMul e1252) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1256_12 : e1256.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_12 derivative_1255_12).trans (by with_unfolding_all rfl)

theorem derivative_1257_12 : e1257.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_12) (congrArg (Expr.smartMul e1256) derivative_248_12)).trans (by with_unfolding_all rfl)

theorem derivative_1258_12 : e1258.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_12) (congrArg (Expr.smartMul e1257) derivative_246_12)).trans (by with_unfolding_all rfl)

theorem derivative_1259_12 : e1259.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_12) (congrArg (Expr.smartMul e1258) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_1260_12 : e1260.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_12) (congrArg (Expr.smartMul e1252) derivative_147_12)).trans (by with_unfolding_all rfl)

theorem derivative_1261_12 : e1261.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_12 derivative_1260_12).trans (by with_unfolding_all rfl)

theorem derivative_1262_12 : e1262.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_12) (congrArg (Expr.smartMul e1261) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_1263_12 : e1263.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_12 derivative_1262_12).trans (by with_unfolding_all rfl)

theorem derivative_1264_12 : e1264.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_12).trans (by with_unfolding_all rfl)

theorem derivative_1265_12 : e1265.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_12) (congrArg (Expr.smartMul e1264) derivative_243_12)).trans (by with_unfolding_all rfl)

theorem derivative_1266_12 : e1266.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_12) (congrArg (Expr.smartMul e1265) derivative_241_12)).trans (by with_unfolding_all rfl)

theorem derivative_1267_12 : e1267.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_12) (congrArg (Expr.smartMul e1266) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_1268_12 : e1268.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_12) (congrArg (Expr.smartMul e1261) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_1269_12 : e1269.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_12) (congrArg (Expr.smartMul e1268) derivative_184_12)).trans (by with_unfolding_all rfl)

theorem derivative_1270_12 : e1270.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_12 derivative_1269_12).trans (by with_unfolding_all rfl)

theorem derivative_1271_12 : e1271.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_12 derivative_1270_12).trans (by with_unfolding_all rfl)

theorem derivative_1272_12 : e1272.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_12) (congrArg (Expr.smartMul e1271) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1273_12 : e1273.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_12) (congrArg (Expr.smartMul e1265) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1274_12 : e1274.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_12) (congrArg (Expr.smartMul e1261) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1275_12 : e1275.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_12).trans (by with_unfolding_all rfl)

theorem derivative_1276_12 : e1276.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_12 derivative_1275_12).trans (by with_unfolding_all rfl)

theorem derivative_1277_12 : e1277.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_12) (congrArg (Expr.smartMul e1276) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_1278_12 : e1278.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_12) (congrArg (Expr.smartMul e1261) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1279_12 : e1279.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_12) (congrArg (Expr.smartMul e1265) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1280_12 : e1280.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_12 derivative_1279_12).trans (by with_unfolding_all rfl)

theorem derivative_1281_12 : e1281.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_12) (congrArg (Expr.smartMul e1280) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_1282_12 : e1282.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_12 derivative_1281_12).trans (by with_unfolding_all rfl)

theorem derivative_1283_12 : e1283.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_12).trans (by with_unfolding_all rfl)

theorem derivative_1284_12 : e1284.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_12) (congrArg (Expr.smartMul e1283) derivative_257_12)).trans (by with_unfolding_all rfl)

theorem derivative_1285_12 : e1285.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_12) (congrArg (Expr.smartMul e1284) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1286_12 : e1286.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_12) (congrArg (Expr.smartMul e1280) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1287_12 : e1287.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_12 derivative_1286_12).trans (by with_unfolding_all rfl)

theorem derivative_1288_12 : e1288.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_12) (congrArg (Expr.smartMul e1287) derivative_172_12)).trans (by with_unfolding_all rfl)

theorem derivative_1289_12 : e1289.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_12 derivative_1288_12).trans (by with_unfolding_all rfl)

theorem derivative_1290_12 : e1290.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_12) (congrArg (Expr.smartMul e1289) derivative_251_12)).trans (by with_unfolding_all rfl)

theorem derivative_1291_12 : e1291.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_12) (congrArg (Expr.smartMul e1290) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_1292_12 : e1292.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_12) (congrArg (Expr.smartMul e1284) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_1293_12 : e1293.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_12) (congrArg (Expr.smartMul e1265) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_1294_12 : e1294.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_12 derivative_1293_12).trans (by with_unfolding_all rfl)

theorem derivative_1295_12 : e1295.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_12) (congrArg (Expr.smartMul e1294) derivative_181_12)).trans (by with_unfolding_all rfl)

theorem derivative_1296_12 : e1296.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_12 derivative_1295_12).trans (by with_unfolding_all rfl)

theorem derivative_1297_12 : e1297.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_12) (congrArg (Expr.smartMul e1296) derivative_186_12)).trans (by with_unfolding_all rfl)

theorem derivative_1298_12 : e1298.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_12 derivative_1297_12).trans (by with_unfolding_all rfl)

theorem derivative_1299_12 : e1299.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_12) (congrArg (Expr.smartMul e1287) derivative_260_12)).trans (by with_unfolding_all rfl)

theorem derivative_1300_12 : e1300.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_12) (congrArg (Expr.smartMul e1299) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_1301_12 : e1301.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_12) (congrArg (Expr.smartMul e1280) derivative_158_12)).trans (by with_unfolding_all rfl)

theorem derivative_1302_12 : e1302.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_12) (congrArg (Expr.smartMul e1284) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_1303_12 : e1303.diff ⟨12, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_12).trans (by with_unfolding_all rfl)

theorem derivative_1304_12 : e1304.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_12 derivative_1303_12).trans (by with_unfolding_all rfl)

theorem derivative_1305_12 : e1305.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_12) (congrArg (Expr.smartMul e1304) derivative_177_12)).trans (by with_unfolding_all rfl)

theorem derivative_1306_12 : e1306.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_12 derivative_1305_12).trans (by with_unfolding_all rfl)

theorem derivative_1307_12 : e1307.diff ⟨12, by decide⟩ = e1306 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_12) (congrArg (Expr.smartMul e1306) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_1308_12 : e1308.diff ⟨12, by decide⟩ = e1306 := (congrArg₂ Expr.smartAdd derivative_1298_12 derivative_1307_12).trans (by with_unfolding_all rfl)

theorem derivative_194_13 : e194.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_13).trans (by with_unfolding_all rfl)

theorem derivative_1140_13 : e1140.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_194_13)).trans (by with_unfolding_all rfl)

theorem derivative_191_13 : e191.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_13) (congrArg (Expr.smartMul e6) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_192_13 : e192.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_13).trans (by with_unfolding_all rfl)

theorem derivative_193_13 : e193.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_13).trans (by with_unfolding_all rfl)

theorem derivative_1141_13 : e1141.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_13) (congrArg (Expr.smartMul e1140) derivative_193_13)).trans (by with_unfolding_all rfl)

theorem derivative_1142_13 : e1142.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_13) (congrArg (Expr.smartMul e1141) derivative_5_13)).trans (by with_unfolding_all rfl)

theorem derivative_1143_13 : e1143.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_13) (congrArg (Expr.smartMul e2) derivative_6_13)).trans (by with_unfolding_all rfl)

theorem derivative_1144_13 : e1144.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_13) (congrArg (Expr.smartMul e1143) derivative_7_13)).trans (by with_unfolding_all rfl)

theorem derivative_1145_13 : e1145.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_13 derivative_1144_13).trans (by with_unfolding_all rfl)

theorem derivative_1146_13 : e1146.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_13) (congrArg (Expr.smartMul e1145) derivative_10_13)).trans (by with_unfolding_all rfl)

theorem derivative_1147_13 : e1147.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_13) (congrArg (Expr.smartMul e1145) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1148_13 : e1148.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_13 derivative_1147_13).trans (by with_unfolding_all rfl)

theorem derivative_203_13 : e203.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_13_13)).trans (by with_unfolding_all rfl)

theorem derivative_204_13 : e204.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_13).trans (by with_unfolding_all rfl)

theorem derivative_1149_13 : e1149.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_13) (congrArg (Expr.smartMul e1148) derivative_204_13)).trans (by with_unfolding_all rfl)

theorem derivative_200_13 : e200.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_13) (congrArg (Expr.smartMul e30) derivative_30_13)).trans (by with_unfolding_all rfl)

theorem derivative_201_13 : e201.diff ⟨13, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_13).trans (by with_unfolding_all rfl)

theorem derivative_202_13 : e202.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_13).trans (by with_unfolding_all rfl)

theorem derivative_1150_13 : e1150.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_13) (congrArg (Expr.smartMul e1149) derivative_202_13)).trans (by with_unfolding_all rfl)

theorem derivative_1151_13 : e1151.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_13) (congrArg (Expr.smartMul e1150) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_1152_13 : e1152.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_13) (congrArg (Expr.smartMul e1145) derivative_31_13)).trans (by with_unfolding_all rfl)

theorem derivative_1153_13 : e1153.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_13 derivative_1152_13).trans (by with_unfolding_all rfl)

theorem derivative_1154_13 : e1154.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_13) (congrArg (Expr.smartMul e1153) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_1155_13 : e1155.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_13 derivative_1154_13).trans (by with_unfolding_all rfl)

theorem derivative_1156_13 : e1156.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_13).trans (by with_unfolding_all rfl)

theorem derivative_1157_13 : e1157.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_13) (congrArg (Expr.smartMul e1156) derivative_199_13)).trans (by with_unfolding_all rfl)

theorem derivative_1158_13 : e1158.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_13) (congrArg (Expr.smartMul e1157) derivative_197_13)).trans (by with_unfolding_all rfl)

theorem derivative_1159_13 : e1159.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_13) (congrArg (Expr.smartMul e1158) derivative_68_13)).trans (by with_unfolding_all rfl)

theorem derivative_1160_13 : e1160.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_13) (congrArg (Expr.smartMul e1153) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1161_13 : e1161.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_13) (congrArg (Expr.smartMul e1160) derivative_69_13)).trans (by with_unfolding_all rfl)

theorem derivative_1162_13 : e1162.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_13 derivative_1161_13).trans (by with_unfolding_all rfl)

theorem derivative_1163_13 : e1163.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_13 derivative_1162_13).trans (by with_unfolding_all rfl)

theorem derivative_1164_13 : e1164.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_13) (congrArg (Expr.smartMul e1163) derivative_66_13)).trans (by with_unfolding_all rfl)

theorem derivative_1165_13 : e1165.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_13) (congrArg (Expr.smartMul e1157) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1166_13 : e1166.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_13) (congrArg (Expr.smartMul e1153) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1167_13 : e1167.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_13).trans (by with_unfolding_all rfl)

theorem derivative_1168_13 : e1168.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_13 derivative_1167_13).trans (by with_unfolding_all rfl)

theorem derivative_1169_13 : e1169.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_13) (congrArg (Expr.smartMul e1168) derivative_52_13)).trans (by with_unfolding_all rfl)

theorem derivative_1170_13 : e1170.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_13) (congrArg (Expr.smartMul e1153) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1171_13 : e1171.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_13) (congrArg (Expr.smartMul e1157) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1172_13 : e1172.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_13 derivative_1171_13).trans (by with_unfolding_all rfl)

theorem derivative_1173_13 : e1173.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_13) (congrArg (Expr.smartMul e1172) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_1174_13 : e1174.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_13 derivative_1173_13).trans (by with_unfolding_all rfl)

theorem derivative_1175_13 : e1175.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_13).trans (by with_unfolding_all rfl)

theorem derivative_1176_13 : e1176.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_13) (congrArg (Expr.smartMul e1175) derivative_213_13)).trans (by with_unfolding_all rfl)

theorem derivative_1177_13 : e1177.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_13) (congrArg (Expr.smartMul e1176) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1178_13 : e1178.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_13) (congrArg (Expr.smartMul e1172) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1179_13 : e1179.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_13 derivative_1178_13).trans (by with_unfolding_all rfl)

theorem derivative_1180_13 : e1180.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_13) (congrArg (Expr.smartMul e1179) derivative_56_13)).trans (by with_unfolding_all rfl)

theorem derivative_1181_13 : e1181.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_13 derivative_1180_13).trans (by with_unfolding_all rfl)

theorem derivative_1182_13 : e1182.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_13) (congrArg (Expr.smartMul e1181) derivative_207_13)).trans (by with_unfolding_all rfl)

theorem derivative_1183_13 : e1183.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_13) (congrArg (Expr.smartMul e1182) derivative_63_13)).trans (by with_unfolding_all rfl)

theorem derivative_1184_13 : e1184.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_13) (congrArg (Expr.smartMul e1176) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_1185_13 : e1185.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_13) (congrArg (Expr.smartMul e1157) derivative_49_13)).trans (by with_unfolding_all rfl)

theorem derivative_1186_13 : e1186.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_13 derivative_1185_13).trans (by with_unfolding_all rfl)

theorem derivative_1187_13 : e1187.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_13) (congrArg (Expr.smartMul e1186) derivative_65_13)).trans (by with_unfolding_all rfl)

theorem derivative_1188_13 : e1188.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_13 derivative_1187_13).trans (by with_unfolding_all rfl)

theorem derivative_1189_13 : e1189.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_13) (congrArg (Expr.smartMul e1188) derivative_71_13)).trans (by with_unfolding_all rfl)

theorem derivative_1190_13 : e1190.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_13 derivative_1189_13).trans (by with_unfolding_all rfl)

theorem derivative_1191_13 : e1191.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_13) (congrArg (Expr.smartMul e1179) derivative_216_13)).trans (by with_unfolding_all rfl)

theorem derivative_1192_13 : e1192.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_13) (congrArg (Expr.smartMul e1191) derivative_60_13)).trans (by with_unfolding_all rfl)

theorem derivative_1193_13 : e1193.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_13) (congrArg (Expr.smartMul e1172) derivative_42_13)).trans (by with_unfolding_all rfl)

theorem derivative_1194_13 : e1194.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_13) (congrArg (Expr.smartMul e1176) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_1195_13 : e1195.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_13).trans (by with_unfolding_all rfl)

theorem derivative_1196_13 : e1196.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_13 derivative_1195_13).trans (by with_unfolding_all rfl)

theorem derivative_1197_13 : e1197.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_13) (congrArg (Expr.smartMul e1196) derivative_61_13)).trans (by with_unfolding_all rfl)

theorem derivative_1198_13 : e1198.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_13 derivative_1197_13).trans (by with_unfolding_all rfl)

theorem derivative_1199_13 : e1199.diff ⟨13, by decide⟩ = e1198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_13) (congrArg (Expr.smartMul e1198) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1200_13 : e1200.diff ⟨13, by decide⟩ = e1198 := (congrArg₂ Expr.smartAdd derivative_1190_13 derivative_1199_13).trans (by with_unfolding_all rfl)

theorem derivative_1201_13 : e1201.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_13) (congrArg (Expr.smartMul e1198) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1202_13 : e1202.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_13 derivative_1201_13).trans (by with_unfolding_all rfl)

theorem derivative_1203_13 : e1203.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_13) (congrArg (Expr.smartMul e1202) derivative_226_13)).trans (by with_unfolding_all rfl)

theorem derivative_1204_13 : e1204.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_13) (congrArg (Expr.smartMul e1203) derivative_224_13)).trans (by with_unfolding_all rfl)

theorem derivative_1205_13 : e1205.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_13) (congrArg (Expr.smartMul e1204) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_1206_13 : e1206.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_13) (congrArg (Expr.smartMul e1198) derivative_90_13)).trans (by with_unfolding_all rfl)

theorem derivative_1207_13 : e1207.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_13 derivative_1206_13).trans (by with_unfolding_all rfl)

theorem derivative_1208_13 : e1208.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_13) (congrArg (Expr.smartMul e1207) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_1209_13 : e1209.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_13 derivative_1208_13).trans (by with_unfolding_all rfl)

theorem derivative_1210_13 : e1210.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_13).trans (by with_unfolding_all rfl)

theorem derivative_1211_13 : e1211.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_13) (congrArg (Expr.smartMul e1210) derivative_221_13)).trans (by with_unfolding_all rfl)

theorem derivative_1212_13 : e1212.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_13) (congrArg (Expr.smartMul e1211) derivative_219_13)).trans (by with_unfolding_all rfl)

theorem derivative_1213_13 : e1213.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_13) (congrArg (Expr.smartMul e1212) derivative_126_13)).trans (by with_unfolding_all rfl)

theorem derivative_1214_13 : e1214.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_13) (congrArg (Expr.smartMul e1207) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1215_13 : e1215.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_13) (congrArg (Expr.smartMul e1214) derivative_127_13)).trans (by with_unfolding_all rfl)

theorem derivative_1216_13 : e1216.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_13 derivative_1215_13).trans (by with_unfolding_all rfl)

theorem derivative_1217_13 : e1217.diff ⟨13, by decide⟩ = e1198 := (congrArg₂ Expr.smartAdd derivative_1200_13 derivative_1216_13).trans (by with_unfolding_all rfl)

theorem derivative_1218_13 : e1218.diff ⟨13, by decide⟩ = e13480 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_13) (congrArg (Expr.smartMul e1217) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1219_13 : e1219.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_13) (congrArg (Expr.smartMul e1211) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1220_13 : e1220.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_13) (congrArg (Expr.smartMul e1207) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1221_13 : e1221.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_13).trans (by with_unfolding_all rfl)

theorem derivative_1222_13 : e1222.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_13 derivative_1221_13).trans (by with_unfolding_all rfl)

theorem derivative_1223_13 : e1223.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_13) (congrArg (Expr.smartMul e1222) derivative_111_13)).trans (by with_unfolding_all rfl)

theorem derivative_1224_13 : e1224.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_13) (congrArg (Expr.smartMul e1207) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1225_13 : e1225.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_13) (congrArg (Expr.smartMul e1211) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1226_13 : e1226.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_13 derivative_1225_13).trans (by with_unfolding_all rfl)

theorem derivative_1227_13 : e1227.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_13) (congrArg (Expr.smartMul e1226) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_1228_13 : e1228.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_13 derivative_1227_13).trans (by with_unfolding_all rfl)

theorem derivative_1229_13 : e1229.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_13).trans (by with_unfolding_all rfl)

theorem derivative_1230_13 : e1230.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_13) (congrArg (Expr.smartMul e1229) derivative_235_13)).trans (by with_unfolding_all rfl)

theorem derivative_1231_13 : e1231.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_13) (congrArg (Expr.smartMul e1230) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1232_13 : e1232.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_13) (congrArg (Expr.smartMul e1226) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1233_13 : e1233.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_13 derivative_1232_13).trans (by with_unfolding_all rfl)

theorem derivative_1234_13 : e1234.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_13) (congrArg (Expr.smartMul e1233) derivative_115_13)).trans (by with_unfolding_all rfl)

theorem derivative_1235_13 : e1235.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_13 derivative_1234_13).trans (by with_unfolding_all rfl)

theorem derivative_1236_13 : e1236.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_13) (congrArg (Expr.smartMul e1235) derivative_229_13)).trans (by with_unfolding_all rfl)

theorem derivative_1237_13 : e1237.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_13) (congrArg (Expr.smartMul e1236) derivative_122_13)).trans (by with_unfolding_all rfl)

theorem derivative_1238_13 : e1238.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_13) (congrArg (Expr.smartMul e1230) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_1239_13 : e1239.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_13) (congrArg (Expr.smartMul e1211) derivative_108_13)).trans (by with_unfolding_all rfl)

theorem derivative_1240_13 : e1240.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_13 derivative_1239_13).trans (by with_unfolding_all rfl)

theorem derivative_1241_13 : e1241.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_13) (congrArg (Expr.smartMul e1240) derivative_124_13)).trans (by with_unfolding_all rfl)

theorem derivative_1242_13 : e1242.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_13 derivative_1241_13).trans (by with_unfolding_all rfl)

theorem derivative_1243_13 : e1243.diff ⟨13, by decide⟩ = e15005 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_13) (congrArg (Expr.smartMul e1242) derivative_129_13)).trans (by with_unfolding_all rfl)

theorem derivative_1244_13 : e1244.diff ⟨13, by decide⟩ = e15006 := (congrArg₂ Expr.smartAdd derivative_1218_13 derivative_1243_13).trans (by with_unfolding_all rfl)

theorem derivative_1245_13 : e1245.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_13) (congrArg (Expr.smartMul e1233) derivative_238_13)).trans (by with_unfolding_all rfl)

theorem derivative_1246_13 : e1246.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_13) (congrArg (Expr.smartMul e1245) derivative_119_13)).trans (by with_unfolding_all rfl)

theorem derivative_1247_13 : e1247.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_13) (congrArg (Expr.smartMul e1226) derivative_101_13)).trans (by with_unfolding_all rfl)

theorem derivative_1248_13 : e1248.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_13) (congrArg (Expr.smartMul e1230) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_1249_13 : e1249.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_13).trans (by with_unfolding_all rfl)

theorem derivative_1250_13 : e1250.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_13 derivative_1249_13).trans (by with_unfolding_all rfl)

theorem derivative_1251_13 : e1251.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_13) (congrArg (Expr.smartMul e1250) derivative_120_13)).trans (by with_unfolding_all rfl)

theorem derivative_1252_13 : e1252.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_13 derivative_1251_13).trans (by with_unfolding_all rfl)

theorem derivative_1253_13 : e1253.diff ⟨13, by decide⟩ = e1252 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_13) (congrArg (Expr.smartMul e1252) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_1254_13 : e1254.diff ⟨13, by decide⟩ = e15007 := (congrArg₂ Expr.smartAdd derivative_1244_13 derivative_1253_13).trans (by with_unfolding_all rfl)

theorem derivative_1255_13 : e1255.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_13) (congrArg (Expr.smartMul e1252) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1256_13 : e1256.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_13 derivative_1255_13).trans (by with_unfolding_all rfl)

theorem derivative_1257_13 : e1257.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_13) (congrArg (Expr.smartMul e1256) derivative_248_13)).trans (by with_unfolding_all rfl)

theorem derivative_1258_13 : e1258.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_13) (congrArg (Expr.smartMul e1257) derivative_246_13)).trans (by with_unfolding_all rfl)

theorem derivative_1259_13 : e1259.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_13) (congrArg (Expr.smartMul e1258) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_1260_13 : e1260.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_13) (congrArg (Expr.smartMul e1252) derivative_147_13)).trans (by with_unfolding_all rfl)

theorem derivative_1261_13 : e1261.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_13 derivative_1260_13).trans (by with_unfolding_all rfl)

theorem derivative_1262_13 : e1262.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_13) (congrArg (Expr.smartMul e1261) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_1263_13 : e1263.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_13 derivative_1262_13).trans (by with_unfolding_all rfl)

theorem derivative_1264_13 : e1264.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_13).trans (by with_unfolding_all rfl)

theorem derivative_1265_13 : e1265.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_13) (congrArg (Expr.smartMul e1264) derivative_243_13)).trans (by with_unfolding_all rfl)

theorem derivative_1266_13 : e1266.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_13) (congrArg (Expr.smartMul e1265) derivative_241_13)).trans (by with_unfolding_all rfl)

theorem derivative_1267_13 : e1267.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_13) (congrArg (Expr.smartMul e1266) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_1268_13 : e1268.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_13) (congrArg (Expr.smartMul e1261) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_1269_13 : e1269.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_13) (congrArg (Expr.smartMul e1268) derivative_184_13)).trans (by with_unfolding_all rfl)

theorem derivative_1270_13 : e1270.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_13 derivative_1269_13).trans (by with_unfolding_all rfl)

theorem derivative_1271_13 : e1271.diff ⟨13, by decide⟩ = e15007 := (congrArg₂ Expr.smartAdd derivative_1254_13 derivative_1270_13).trans (by with_unfolding_all rfl)

theorem derivative_1272_13 : e1272.diff ⟨13, by decide⟩ = e15008 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_13) (congrArg (Expr.smartMul e1271) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1273_13 : e1273.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_13) (congrArg (Expr.smartMul e1265) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1274_13 : e1274.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_13) (congrArg (Expr.smartMul e1261) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1275_13 : e1275.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_13).trans (by with_unfolding_all rfl)

theorem derivative_1276_13 : e1276.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_13 derivative_1275_13).trans (by with_unfolding_all rfl)

theorem derivative_1277_13 : e1277.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_13) (congrArg (Expr.smartMul e1276) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_1278_13 : e1278.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_13) (congrArg (Expr.smartMul e1261) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1279_13 : e1279.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_13) (congrArg (Expr.smartMul e1265) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1280_13 : e1280.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_13 derivative_1279_13).trans (by with_unfolding_all rfl)

theorem derivative_1281_13 : e1281.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_13) (congrArg (Expr.smartMul e1280) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_1282_13 : e1282.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_13 derivative_1281_13).trans (by with_unfolding_all rfl)

theorem derivative_1283_13 : e1283.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_13).trans (by with_unfolding_all rfl)

theorem derivative_1284_13 : e1284.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_13) (congrArg (Expr.smartMul e1283) derivative_257_13)).trans (by with_unfolding_all rfl)

theorem derivative_1285_13 : e1285.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_13) (congrArg (Expr.smartMul e1284) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1286_13 : e1286.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_13) (congrArg (Expr.smartMul e1280) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1287_13 : e1287.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_13 derivative_1286_13).trans (by with_unfolding_all rfl)

theorem derivative_1288_13 : e1288.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_13) (congrArg (Expr.smartMul e1287) derivative_172_13)).trans (by with_unfolding_all rfl)

theorem derivative_1289_13 : e1289.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_13 derivative_1288_13).trans (by with_unfolding_all rfl)

theorem derivative_1290_13 : e1290.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_13) (congrArg (Expr.smartMul e1289) derivative_251_13)).trans (by with_unfolding_all rfl)

theorem derivative_1291_13 : e1291.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_13) (congrArg (Expr.smartMul e1290) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_1292_13 : e1292.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_13) (congrArg (Expr.smartMul e1284) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_1293_13 : e1293.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_13) (congrArg (Expr.smartMul e1265) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_1294_13 : e1294.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_13 derivative_1293_13).trans (by with_unfolding_all rfl)

theorem derivative_1295_13 : e1295.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_13) (congrArg (Expr.smartMul e1294) derivative_181_13)).trans (by with_unfolding_all rfl)

theorem derivative_1296_13 : e1296.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_13 derivative_1295_13).trans (by with_unfolding_all rfl)

theorem derivative_1297_13 : e1297.diff ⟨13, by decide⟩ = e15009 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_13) (congrArg (Expr.smartMul e1296) derivative_186_13)).trans (by with_unfolding_all rfl)

theorem derivative_1298_13 : e1298.diff ⟨13, by decide⟩ = e15010 := (congrArg₂ Expr.smartAdd derivative_1272_13 derivative_1297_13).trans (by with_unfolding_all rfl)

theorem derivative_1299_13 : e1299.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_13) (congrArg (Expr.smartMul e1287) derivative_260_13)).trans (by with_unfolding_all rfl)

theorem derivative_1300_13 : e1300.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_13) (congrArg (Expr.smartMul e1299) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_1301_13 : e1301.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_13) (congrArg (Expr.smartMul e1280) derivative_158_13)).trans (by with_unfolding_all rfl)

theorem derivative_1302_13 : e1302.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_13) (congrArg (Expr.smartMul e1284) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_1303_13 : e1303.diff ⟨13, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_13).trans (by with_unfolding_all rfl)

theorem derivative_1304_13 : e1304.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_13 derivative_1303_13).trans (by with_unfolding_all rfl)

theorem derivative_1305_13 : e1305.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_13) (congrArg (Expr.smartMul e1304) derivative_177_13)).trans (by with_unfolding_all rfl)

theorem derivative_1306_13 : e1306.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_13 derivative_1305_13).trans (by with_unfolding_all rfl)

theorem derivative_1307_13 : e1307.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_13) (congrArg (Expr.smartMul e1306) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_1308_13 : e1308.diff ⟨13, by decide⟩ = e15010 := (congrArg₂ Expr.smartAdd derivative_1298_13 derivative_1307_13).trans (by with_unfolding_all rfl)

theorem derivative_194_14 : e194.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_14).trans (by with_unfolding_all rfl)

theorem derivative_1140_14 : e1140.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_194_14)).trans (by with_unfolding_all rfl)

theorem derivative_191_14 : e191.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_14) (congrArg (Expr.smartMul e6) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_192_14 : e192.diff ⟨14, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_14).trans (by with_unfolding_all rfl)

theorem derivative_193_14 : e193.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_14).trans (by with_unfolding_all rfl)

theorem derivative_1141_14 : e1141.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_14) (congrArg (Expr.smartMul e1140) derivative_193_14)).trans (by with_unfolding_all rfl)

theorem derivative_1142_14 : e1142.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_14) (congrArg (Expr.smartMul e1141) derivative_5_14)).trans (by with_unfolding_all rfl)

theorem derivative_1143_14 : e1143.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_14) (congrArg (Expr.smartMul e2) derivative_6_14)).trans (by with_unfolding_all rfl)

theorem derivative_1144_14 : e1144.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_14) (congrArg (Expr.smartMul e1143) derivative_7_14)).trans (by with_unfolding_all rfl)

theorem derivative_1145_14 : e1145.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_14 derivative_1144_14).trans (by with_unfolding_all rfl)

theorem derivative_1146_14 : e1146.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_14) (congrArg (Expr.smartMul e1145) derivative_10_14)).trans (by with_unfolding_all rfl)

theorem derivative_1147_14 : e1147.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_14) (congrArg (Expr.smartMul e1145) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1148_14 : e1148.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_14 derivative_1147_14).trans (by with_unfolding_all rfl)

theorem derivative_203_14 : e203.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_13_14)).trans (by with_unfolding_all rfl)

theorem derivative_204_14 : e204.diff ⟨14, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_14).trans (by with_unfolding_all rfl)

theorem derivative_1149_14 : e1149.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_14) (congrArg (Expr.smartMul e1148) derivative_204_14)).trans (by with_unfolding_all rfl)

theorem derivative_200_14 : e200.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_14) (congrArg (Expr.smartMul e30) derivative_30_14)).trans (by with_unfolding_all rfl)

theorem derivative_201_14 : e201.diff ⟨14, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_14).trans (by with_unfolding_all rfl)

theorem derivative_202_14 : e202.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_14).trans (by with_unfolding_all rfl)

theorem derivative_1150_14 : e1150.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_14) (congrArg (Expr.smartMul e1149) derivative_202_14)).trans (by with_unfolding_all rfl)

theorem derivative_1151_14 : e1151.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_14) (congrArg (Expr.smartMul e1150) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_1152_14 : e1152.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_14) (congrArg (Expr.smartMul e1145) derivative_31_14)).trans (by with_unfolding_all rfl)

theorem derivative_1153_14 : e1153.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_14 derivative_1152_14).trans (by with_unfolding_all rfl)

theorem derivative_1154_14 : e1154.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_14) (congrArg (Expr.smartMul e1153) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_1155_14 : e1155.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_14 derivative_1154_14).trans (by with_unfolding_all rfl)

theorem derivative_1156_14 : e1156.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_14).trans (by with_unfolding_all rfl)

theorem derivative_1157_14 : e1157.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_14) (congrArg (Expr.smartMul e1156) derivative_199_14)).trans (by with_unfolding_all rfl)

theorem derivative_1158_14 : e1158.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_14) (congrArg (Expr.smartMul e1157) derivative_197_14)).trans (by with_unfolding_all rfl)

theorem derivative_1159_14 : e1159.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_14) (congrArg (Expr.smartMul e1158) derivative_68_14)).trans (by with_unfolding_all rfl)

theorem derivative_1160_14 : e1160.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_14) (congrArg (Expr.smartMul e1153) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1161_14 : e1161.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_14) (congrArg (Expr.smartMul e1160) derivative_69_14)).trans (by with_unfolding_all rfl)

theorem derivative_1162_14 : e1162.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_14 derivative_1161_14).trans (by with_unfolding_all rfl)

theorem derivative_1163_14 : e1163.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_14 derivative_1162_14).trans (by with_unfolding_all rfl)

theorem derivative_1164_14 : e1164.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_14) (congrArg (Expr.smartMul e1163) derivative_66_14)).trans (by with_unfolding_all rfl)

theorem derivative_1165_14 : e1165.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_14) (congrArg (Expr.smartMul e1157) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1166_14 : e1166.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_14) (congrArg (Expr.smartMul e1153) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1167_14 : e1167.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_14).trans (by with_unfolding_all rfl)

theorem derivative_1168_14 : e1168.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_14 derivative_1167_14).trans (by with_unfolding_all rfl)

theorem derivative_1169_14 : e1169.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_14) (congrArg (Expr.smartMul e1168) derivative_52_14)).trans (by with_unfolding_all rfl)

theorem derivative_1170_14 : e1170.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_14) (congrArg (Expr.smartMul e1153) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1171_14 : e1171.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_14) (congrArg (Expr.smartMul e1157) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1172_14 : e1172.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_14 derivative_1171_14).trans (by with_unfolding_all rfl)

theorem derivative_1173_14 : e1173.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_14) (congrArg (Expr.smartMul e1172) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_1174_14 : e1174.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_14 derivative_1173_14).trans (by with_unfolding_all rfl)

theorem derivative_1175_14 : e1175.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_14).trans (by with_unfolding_all rfl)

theorem derivative_1176_14 : e1176.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_14) (congrArg (Expr.smartMul e1175) derivative_213_14)).trans (by with_unfolding_all rfl)

theorem derivative_1177_14 : e1177.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_14) (congrArg (Expr.smartMul e1176) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1178_14 : e1178.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_14) (congrArg (Expr.smartMul e1172) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1179_14 : e1179.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_14 derivative_1178_14).trans (by with_unfolding_all rfl)

theorem derivative_1180_14 : e1180.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_14) (congrArg (Expr.smartMul e1179) derivative_56_14)).trans (by with_unfolding_all rfl)

theorem derivative_1181_14 : e1181.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_14 derivative_1180_14).trans (by with_unfolding_all rfl)

theorem derivative_1182_14 : e1182.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_14) (congrArg (Expr.smartMul e1181) derivative_207_14)).trans (by with_unfolding_all rfl)

theorem derivative_1183_14 : e1183.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_14) (congrArg (Expr.smartMul e1182) derivative_63_14)).trans (by with_unfolding_all rfl)

theorem derivative_1184_14 : e1184.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_14) (congrArg (Expr.smartMul e1176) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_1185_14 : e1185.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_14) (congrArg (Expr.smartMul e1157) derivative_49_14)).trans (by with_unfolding_all rfl)

theorem derivative_1186_14 : e1186.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_14 derivative_1185_14).trans (by with_unfolding_all rfl)

theorem derivative_1187_14 : e1187.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_14) (congrArg (Expr.smartMul e1186) derivative_65_14)).trans (by with_unfolding_all rfl)

theorem derivative_1188_14 : e1188.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_14 derivative_1187_14).trans (by with_unfolding_all rfl)

theorem derivative_1189_14 : e1189.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_14) (congrArg (Expr.smartMul e1188) derivative_71_14)).trans (by with_unfolding_all rfl)

theorem derivative_1190_14 : e1190.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_14 derivative_1189_14).trans (by with_unfolding_all rfl)

theorem derivative_1191_14 : e1191.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_14) (congrArg (Expr.smartMul e1179) derivative_216_14)).trans (by with_unfolding_all rfl)

theorem derivative_1192_14 : e1192.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_14) (congrArg (Expr.smartMul e1191) derivative_60_14)).trans (by with_unfolding_all rfl)

theorem derivative_1193_14 : e1193.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_14) (congrArg (Expr.smartMul e1172) derivative_42_14)).trans (by with_unfolding_all rfl)

theorem derivative_1194_14 : e1194.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_14) (congrArg (Expr.smartMul e1176) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_1195_14 : e1195.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_14).trans (by with_unfolding_all rfl)

theorem derivative_1196_14 : e1196.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_14 derivative_1195_14).trans (by with_unfolding_all rfl)

theorem derivative_1197_14 : e1197.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_14) (congrArg (Expr.smartMul e1196) derivative_61_14)).trans (by with_unfolding_all rfl)

theorem derivative_1198_14 : e1198.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_14 derivative_1197_14).trans (by with_unfolding_all rfl)

theorem derivative_1199_14 : e1199.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_14) (congrArg (Expr.smartMul e1198) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1200_14 : e1200.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_14 derivative_1199_14).trans (by with_unfolding_all rfl)

theorem derivative_1201_14 : e1201.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_14) (congrArg (Expr.smartMul e1198) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1202_14 : e1202.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_14 derivative_1201_14).trans (by with_unfolding_all rfl)

theorem derivative_1203_14 : e1203.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_14) (congrArg (Expr.smartMul e1202) derivative_226_14)).trans (by with_unfolding_all rfl)

theorem derivative_1204_14 : e1204.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_14) (congrArg (Expr.smartMul e1203) derivative_224_14)).trans (by with_unfolding_all rfl)

theorem derivative_1205_14 : e1205.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_14) (congrArg (Expr.smartMul e1204) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_1206_14 : e1206.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_14) (congrArg (Expr.smartMul e1198) derivative_90_14)).trans (by with_unfolding_all rfl)

theorem derivative_1207_14 : e1207.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_14 derivative_1206_14).trans (by with_unfolding_all rfl)

theorem derivative_1208_14 : e1208.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_14) (congrArg (Expr.smartMul e1207) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_1209_14 : e1209.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_14 derivative_1208_14).trans (by with_unfolding_all rfl)

theorem derivative_1210_14 : e1210.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_14).trans (by with_unfolding_all rfl)

theorem derivative_1211_14 : e1211.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_14) (congrArg (Expr.smartMul e1210) derivative_221_14)).trans (by with_unfolding_all rfl)

theorem derivative_1212_14 : e1212.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_14) (congrArg (Expr.smartMul e1211) derivative_219_14)).trans (by with_unfolding_all rfl)

theorem derivative_1213_14 : e1213.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_14) (congrArg (Expr.smartMul e1212) derivative_126_14)).trans (by with_unfolding_all rfl)

theorem derivative_1214_14 : e1214.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_14) (congrArg (Expr.smartMul e1207) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1215_14 : e1215.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_14) (congrArg (Expr.smartMul e1214) derivative_127_14)).trans (by with_unfolding_all rfl)

theorem derivative_1216_14 : e1216.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_14 derivative_1215_14).trans (by with_unfolding_all rfl)

theorem derivative_1217_14 : e1217.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_14 derivative_1216_14).trans (by with_unfolding_all rfl)

theorem derivative_1218_14 : e1218.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_14) (congrArg (Expr.smartMul e1217) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1219_14 : e1219.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_14) (congrArg (Expr.smartMul e1211) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1220_14 : e1220.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_14) (congrArg (Expr.smartMul e1207) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1221_14 : e1221.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_14).trans (by with_unfolding_all rfl)

theorem derivative_1222_14 : e1222.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_14 derivative_1221_14).trans (by with_unfolding_all rfl)

theorem derivative_1223_14 : e1223.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_14) (congrArg (Expr.smartMul e1222) derivative_111_14)).trans (by with_unfolding_all rfl)

theorem derivative_1224_14 : e1224.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_14) (congrArg (Expr.smartMul e1207) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1225_14 : e1225.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_14) (congrArg (Expr.smartMul e1211) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1226_14 : e1226.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_14 derivative_1225_14).trans (by with_unfolding_all rfl)

theorem derivative_1227_14 : e1227.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_14) (congrArg (Expr.smartMul e1226) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_1228_14 : e1228.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_14 derivative_1227_14).trans (by with_unfolding_all rfl)

theorem derivative_1229_14 : e1229.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_14).trans (by with_unfolding_all rfl)

theorem derivative_1230_14 : e1230.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_14) (congrArg (Expr.smartMul e1229) derivative_235_14)).trans (by with_unfolding_all rfl)

theorem derivative_1231_14 : e1231.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_14) (congrArg (Expr.smartMul e1230) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1232_14 : e1232.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_14) (congrArg (Expr.smartMul e1226) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1233_14 : e1233.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_14 derivative_1232_14).trans (by with_unfolding_all rfl)

theorem derivative_1234_14 : e1234.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_14) (congrArg (Expr.smartMul e1233) derivative_115_14)).trans (by with_unfolding_all rfl)

theorem derivative_1235_14 : e1235.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_14 derivative_1234_14).trans (by with_unfolding_all rfl)

theorem derivative_1236_14 : e1236.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_14) (congrArg (Expr.smartMul e1235) derivative_229_14)).trans (by with_unfolding_all rfl)

theorem derivative_1237_14 : e1237.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_14) (congrArg (Expr.smartMul e1236) derivative_122_14)).trans (by with_unfolding_all rfl)

theorem derivative_1238_14 : e1238.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_14) (congrArg (Expr.smartMul e1230) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_1239_14 : e1239.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_14) (congrArg (Expr.smartMul e1211) derivative_108_14)).trans (by with_unfolding_all rfl)

theorem derivative_1240_14 : e1240.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_14 derivative_1239_14).trans (by with_unfolding_all rfl)

theorem derivative_1241_14 : e1241.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_14) (congrArg (Expr.smartMul e1240) derivative_124_14)).trans (by with_unfolding_all rfl)

theorem derivative_1242_14 : e1242.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_14 derivative_1241_14).trans (by with_unfolding_all rfl)

theorem derivative_1243_14 : e1243.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_14) (congrArg (Expr.smartMul e1242) derivative_129_14)).trans (by with_unfolding_all rfl)

theorem derivative_1244_14 : e1244.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_14 derivative_1243_14).trans (by with_unfolding_all rfl)

theorem derivative_1245_14 : e1245.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_14) (congrArg (Expr.smartMul e1233) derivative_238_14)).trans (by with_unfolding_all rfl)

theorem derivative_1246_14 : e1246.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_14) (congrArg (Expr.smartMul e1245) derivative_119_14)).trans (by with_unfolding_all rfl)

theorem derivative_1247_14 : e1247.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_14) (congrArg (Expr.smartMul e1226) derivative_101_14)).trans (by with_unfolding_all rfl)

theorem derivative_1248_14 : e1248.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_14) (congrArg (Expr.smartMul e1230) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_1249_14 : e1249.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_14).trans (by with_unfolding_all rfl)

theorem derivative_1250_14 : e1250.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_14 derivative_1249_14).trans (by with_unfolding_all rfl)

theorem derivative_1251_14 : e1251.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_14) (congrArg (Expr.smartMul e1250) derivative_120_14)).trans (by with_unfolding_all rfl)

theorem derivative_1252_14 : e1252.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_14 derivative_1251_14).trans (by with_unfolding_all rfl)

theorem derivative_1253_14 : e1253.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_14) (congrArg (Expr.smartMul e1252) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_1254_14 : e1254.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_14 derivative_1253_14).trans (by with_unfolding_all rfl)

theorem derivative_1255_14 : e1255.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_14) (congrArg (Expr.smartMul e1252) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1256_14 : e1256.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_14 derivative_1255_14).trans (by with_unfolding_all rfl)

theorem derivative_1257_14 : e1257.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_14) (congrArg (Expr.smartMul e1256) derivative_248_14)).trans (by with_unfolding_all rfl)

theorem derivative_1258_14 : e1258.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_14) (congrArg (Expr.smartMul e1257) derivative_246_14)).trans (by with_unfolding_all rfl)

theorem derivative_1259_14 : e1259.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_14) (congrArg (Expr.smartMul e1258) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_1260_14 : e1260.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_14) (congrArg (Expr.smartMul e1252) derivative_147_14)).trans (by with_unfolding_all rfl)

theorem derivative_1261_14 : e1261.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_14 derivative_1260_14).trans (by with_unfolding_all rfl)

theorem derivative_1262_14 : e1262.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_14) (congrArg (Expr.smartMul e1261) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_1263_14 : e1263.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_14 derivative_1262_14).trans (by with_unfolding_all rfl)

theorem derivative_1264_14 : e1264.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_14).trans (by with_unfolding_all rfl)

theorem derivative_1265_14 : e1265.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_14) (congrArg (Expr.smartMul e1264) derivative_243_14)).trans (by with_unfolding_all rfl)

theorem derivative_1266_14 : e1266.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_14) (congrArg (Expr.smartMul e1265) derivative_241_14)).trans (by with_unfolding_all rfl)

theorem derivative_1267_14 : e1267.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_14) (congrArg (Expr.smartMul e1266) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_1268_14 : e1268.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_14) (congrArg (Expr.smartMul e1261) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_1269_14 : e1269.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_14) (congrArg (Expr.smartMul e1268) derivative_184_14)).trans (by with_unfolding_all rfl)

theorem derivative_1270_14 : e1270.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_14 derivative_1269_14).trans (by with_unfolding_all rfl)

theorem derivative_1271_14 : e1271.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_14 derivative_1270_14).trans (by with_unfolding_all rfl)

theorem derivative_1272_14 : e1272.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_14) (congrArg (Expr.smartMul e1271) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1273_14 : e1273.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_14) (congrArg (Expr.smartMul e1265) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1274_14 : e1274.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_14) (congrArg (Expr.smartMul e1261) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1275_14 : e1275.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_14).trans (by with_unfolding_all rfl)

theorem derivative_1276_14 : e1276.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_14 derivative_1275_14).trans (by with_unfolding_all rfl)

theorem derivative_1277_14 : e1277.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_14) (congrArg (Expr.smartMul e1276) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_1278_14 : e1278.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_14) (congrArg (Expr.smartMul e1261) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1279_14 : e1279.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_14) (congrArg (Expr.smartMul e1265) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1280_14 : e1280.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_14 derivative_1279_14).trans (by with_unfolding_all rfl)

theorem derivative_1281_14 : e1281.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_14) (congrArg (Expr.smartMul e1280) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_1282_14 : e1282.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_14 derivative_1281_14).trans (by with_unfolding_all rfl)

theorem derivative_1283_14 : e1283.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_14).trans (by with_unfolding_all rfl)

theorem derivative_1284_14 : e1284.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_14) (congrArg (Expr.smartMul e1283) derivative_257_14)).trans (by with_unfolding_all rfl)

theorem derivative_1285_14 : e1285.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_14) (congrArg (Expr.smartMul e1284) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1286_14 : e1286.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_14) (congrArg (Expr.smartMul e1280) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1287_14 : e1287.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_14 derivative_1286_14).trans (by with_unfolding_all rfl)

theorem derivative_1288_14 : e1288.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_14) (congrArg (Expr.smartMul e1287) derivative_172_14)).trans (by with_unfolding_all rfl)

theorem derivative_1289_14 : e1289.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_14 derivative_1288_14).trans (by with_unfolding_all rfl)

theorem derivative_1290_14 : e1290.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_14) (congrArg (Expr.smartMul e1289) derivative_251_14)).trans (by with_unfolding_all rfl)

theorem derivative_1291_14 : e1291.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_14) (congrArg (Expr.smartMul e1290) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_1292_14 : e1292.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_14) (congrArg (Expr.smartMul e1284) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_1293_14 : e1293.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_14) (congrArg (Expr.smartMul e1265) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_1294_14 : e1294.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_14 derivative_1293_14).trans (by with_unfolding_all rfl)

theorem derivative_1295_14 : e1295.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_14) (congrArg (Expr.smartMul e1294) derivative_181_14)).trans (by with_unfolding_all rfl)

theorem derivative_1296_14 : e1296.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_14 derivative_1295_14).trans (by with_unfolding_all rfl)

theorem derivative_1297_14 : e1297.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_14) (congrArg (Expr.smartMul e1296) derivative_186_14)).trans (by with_unfolding_all rfl)

theorem derivative_1298_14 : e1298.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_14 derivative_1297_14).trans (by with_unfolding_all rfl)

theorem derivative_1299_14 : e1299.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_14) (congrArg (Expr.smartMul e1287) derivative_260_14)).trans (by with_unfolding_all rfl)

theorem derivative_1300_14 : e1300.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_14) (congrArg (Expr.smartMul e1299) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_1301_14 : e1301.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_14) (congrArg (Expr.smartMul e1280) derivative_158_14)).trans (by with_unfolding_all rfl)

theorem derivative_1302_14 : e1302.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_14) (congrArg (Expr.smartMul e1284) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_1303_14 : e1303.diff ⟨14, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_14).trans (by with_unfolding_all rfl)

theorem derivative_1304_14 : e1304.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_14 derivative_1303_14).trans (by with_unfolding_all rfl)

theorem derivative_1305_14 : e1305.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_14) (congrArg (Expr.smartMul e1304) derivative_177_14)).trans (by with_unfolding_all rfl)

theorem derivative_1306_14 : e1306.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_14 derivative_1305_14).trans (by with_unfolding_all rfl)

theorem derivative_1307_14 : e1307.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_14) (congrArg (Expr.smartMul e1306) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_1308_14 : e1308.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1298_14 derivative_1307_14).trans (by with_unfolding_all rfl)

theorem derivative_194_15 : e194.diff ⟨15, by decide⟩ = e15011 := (congrArg Expr.smartNeg derivative_5_15).trans (by with_unfolding_all rfl)

theorem derivative_1140_15 : e1140.diff ⟨15, by decide⟩ = e15012 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_194_15)).trans (by with_unfolding_all rfl)

theorem derivative_191_15 : e191.diff ⟨15, by decide⟩ = e15015 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_15) (congrArg (Expr.smartMul e6) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_192_15 : e192.diff ⟨15, by decide⟩ = e15016 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_15).trans (by with_unfolding_all rfl)

theorem derivative_193_15 : e193.diff ⟨15, by decide⟩ = e15017 := (congrArg Expr.smartNeg derivative_192_15).trans (by with_unfolding_all rfl)

theorem derivative_1141_15 : e1141.diff ⟨15, by decide⟩ = e15019 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_15) (congrArg (Expr.smartMul e1140) derivative_193_15)).trans (by with_unfolding_all rfl)

theorem derivative_1142_15 : e1142.diff ⟨15, by decide⟩ = e15022 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_15) (congrArg (Expr.smartMul e1141) derivative_5_15)).trans (by with_unfolding_all rfl)

theorem derivative_1143_15 : e1143.diff ⟨15, by decide⟩ = e15023 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_15) (congrArg (Expr.smartMul e2) derivative_6_15)).trans (by with_unfolding_all rfl)

theorem derivative_1144_15 : e1144.diff ⟨15, by decide⟩ = e15026 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_15) (congrArg (Expr.smartMul e1143) derivative_7_15)).trans (by with_unfolding_all rfl)

theorem derivative_1145_15 : e1145.diff ⟨15, by decide⟩ = e15027 := (congrArg₂ Expr.smartAdd derivative_1142_15 derivative_1144_15).trans (by with_unfolding_all rfl)

theorem derivative_1146_15 : e1146.diff ⟨15, by decide⟩ = e15028 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_15) (congrArg (Expr.smartMul e1145) derivative_10_15)).trans (by with_unfolding_all rfl)

theorem derivative_1147_15 : e1147.diff ⟨15, by decide⟩ = e15031 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_15) (congrArg (Expr.smartMul e1145) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1148_15 : e1148.diff ⟨15, by decide⟩ = e15032 := (congrArg₂ Expr.smartAdd derivative_1147_15 derivative_1147_15).trans (by with_unfolding_all rfl)

theorem derivative_203_15 : e203.diff ⟨15, by decide⟩ = e15034 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_13_15)).trans (by with_unfolding_all rfl)

theorem derivative_204_15 : e204.diff ⟨15, by decide⟩ = e15035 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_15).trans (by with_unfolding_all rfl)

theorem derivative_1149_15 : e1149.diff ⟨15, by decide⟩ = e15037 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_15) (congrArg (Expr.smartMul e1148) derivative_204_15)).trans (by with_unfolding_all rfl)

theorem derivative_200_15 : e200.diff ⟨15, by decide⟩ = e15040 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_15) (congrArg (Expr.smartMul e30) derivative_30_15)).trans (by with_unfolding_all rfl)

theorem derivative_201_15 : e201.diff ⟨15, by decide⟩ = e15041 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_15).trans (by with_unfolding_all rfl)

theorem derivative_202_15 : e202.diff ⟨15, by decide⟩ = e15042 := (congrArg Expr.smartNeg derivative_201_15).trans (by with_unfolding_all rfl)

theorem derivative_1150_15 : e1150.diff ⟨15, by decide⟩ = e15044 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_15) (congrArg (Expr.smartMul e1149) derivative_202_15)).trans (by with_unfolding_all rfl)

theorem derivative_1151_15 : e1151.diff ⟨15, by decide⟩ = e15047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_15) (congrArg (Expr.smartMul e1150) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_1152_15 : e1152.diff ⟨15, by decide⟩ = e15050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_15) (congrArg (Expr.smartMul e1145) derivative_31_15)).trans (by with_unfolding_all rfl)

theorem derivative_1153_15 : e1153.diff ⟨15, by decide⟩ = e15051 := (congrArg₂ Expr.smartAdd derivative_1151_15 derivative_1152_15).trans (by with_unfolding_all rfl)

theorem derivative_1154_15 : e1154.diff ⟨15, by decide⟩ = e15054 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_15) (congrArg (Expr.smartMul e1153) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_1155_15 : e1155.diff ⟨15, by decide⟩ = e15055 := (congrArg₂ Expr.smartAdd derivative_1154_15 derivative_1154_15).trans (by with_unfolding_all rfl)

theorem derivative_1156_15 : e1156.diff ⟨15, by decide⟩ = e15056 := (congrArg Expr.smartNeg derivative_1155_15).trans (by with_unfolding_all rfl)

theorem derivative_1157_15 : e1157.diff ⟨15, by decide⟩ = e15059 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_15) (congrArg (Expr.smartMul e1156) derivative_199_15)).trans (by with_unfolding_all rfl)

theorem derivative_1158_15 : e1158.diff ⟨15, by decide⟩ = e15062 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_15) (congrArg (Expr.smartMul e1157) derivative_197_15)).trans (by with_unfolding_all rfl)

theorem derivative_1159_15 : e1159.diff ⟨15, by decide⟩ = e15065 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_15) (congrArg (Expr.smartMul e1158) derivative_68_15)).trans (by with_unfolding_all rfl)

theorem derivative_1160_15 : e1160.diff ⟨15, by decide⟩ = e15066 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_15) (congrArg (Expr.smartMul e1153) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1161_15 : e1161.diff ⟨15, by decide⟩ = e15069 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_15) (congrArg (Expr.smartMul e1160) derivative_69_15)).trans (by with_unfolding_all rfl)

theorem derivative_1162_15 : e1162.diff ⟨15, by decide⟩ = e15070 := (congrArg₂ Expr.smartAdd derivative_1159_15 derivative_1161_15).trans (by with_unfolding_all rfl)

theorem derivative_1163_15 : e1163.diff ⟨15, by decide⟩ = e15071 := (congrArg₂ Expr.smartAdd derivative_1146_15 derivative_1162_15).trans (by with_unfolding_all rfl)

theorem derivative_1164_15 : e1164.diff ⟨15, by decide⟩ = e15074 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_15) (congrArg (Expr.smartMul e1163) derivative_66_15)).trans (by with_unfolding_all rfl)

theorem derivative_1165_15 : e1165.diff ⟨15, by decide⟩ = e15075 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_15) (congrArg (Expr.smartMul e1157) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1166_15 : e1166.diff ⟨15, by decide⟩ = e15076 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_15) (congrArg (Expr.smartMul e1153) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1167_15 : e1167.diff ⟨15, by decide⟩ = e15077 := (congrArg Expr.smartNeg derivative_1166_15).trans (by with_unfolding_all rfl)

theorem derivative_1168_15 : e1168.diff ⟨15, by decide⟩ = e15078 := (congrArg₂ Expr.smartAdd derivative_1165_15 derivative_1167_15).trans (by with_unfolding_all rfl)

theorem derivative_1169_15 : e1169.diff ⟨15, by decide⟩ = e15081 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_15) (congrArg (Expr.smartMul e1168) derivative_52_15)).trans (by with_unfolding_all rfl)

theorem derivative_1170_15 : e1170.diff ⟨15, by decide⟩ = e15082 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_15) (congrArg (Expr.smartMul e1153) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1171_15 : e1171.diff ⟨15, by decide⟩ = e15083 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_15) (congrArg (Expr.smartMul e1157) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1172_15 : e1172.diff ⟨15, by decide⟩ = e15084 := (congrArg₂ Expr.smartAdd derivative_1170_15 derivative_1171_15).trans (by with_unfolding_all rfl)

theorem derivative_1173_15 : e1173.diff ⟨15, by decide⟩ = e15087 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_15) (congrArg (Expr.smartMul e1172) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_1174_15 : e1174.diff ⟨15, by decide⟩ = e15088 := (congrArg₂ Expr.smartAdd derivative_1173_15 derivative_1173_15).trans (by with_unfolding_all rfl)

theorem derivative_1175_15 : e1175.diff ⟨15, by decide⟩ = e15089 := (congrArg Expr.smartNeg derivative_1174_15).trans (by with_unfolding_all rfl)

theorem derivative_1176_15 : e1176.diff ⟨15, by decide⟩ = e15092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_15) (congrArg (Expr.smartMul e1175) derivative_213_15)).trans (by with_unfolding_all rfl)

theorem derivative_1177_15 : e1177.diff ⟨15, by decide⟩ = e15093 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_15) (congrArg (Expr.smartMul e1176) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1178_15 : e1178.diff ⟨15, by decide⟩ = e15094 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_15) (congrArg (Expr.smartMul e1172) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1179_15 : e1179.diff ⟨15, by decide⟩ = e15095 := (congrArg₂ Expr.smartAdd derivative_1177_15 derivative_1178_15).trans (by with_unfolding_all rfl)

theorem derivative_1180_15 : e1180.diff ⟨15, by decide⟩ = e15098 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_15) (congrArg (Expr.smartMul e1179) derivative_56_15)).trans (by with_unfolding_all rfl)

theorem derivative_1181_15 : e1181.diff ⟨15, by decide⟩ = e15099 := (congrArg₂ Expr.smartAdd derivative_1169_15 derivative_1180_15).trans (by with_unfolding_all rfl)

theorem derivative_1182_15 : e1182.diff ⟨15, by decide⟩ = e15102 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_15) (congrArg (Expr.smartMul e1181) derivative_207_15)).trans (by with_unfolding_all rfl)

theorem derivative_1183_15 : e1183.diff ⟨15, by decide⟩ = e15105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_15) (congrArg (Expr.smartMul e1182) derivative_63_15)).trans (by with_unfolding_all rfl)

theorem derivative_1184_15 : e1184.diff ⟨15, by decide⟩ = e15108 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_15) (congrArg (Expr.smartMul e1176) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_1185_15 : e1185.diff ⟨15, by decide⟩ = e15111 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_15) (congrArg (Expr.smartMul e1157) derivative_49_15)).trans (by with_unfolding_all rfl)

theorem derivative_1186_15 : e1186.diff ⟨15, by decide⟩ = e15112 := (congrArg₂ Expr.smartAdd derivative_1184_15 derivative_1185_15).trans (by with_unfolding_all rfl)

theorem derivative_1187_15 : e1187.diff ⟨15, by decide⟩ = e15115 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_15) (congrArg (Expr.smartMul e1186) derivative_65_15)).trans (by with_unfolding_all rfl)

theorem derivative_1188_15 : e1188.diff ⟨15, by decide⟩ = e15116 := (congrArg₂ Expr.smartAdd derivative_1183_15 derivative_1187_15).trans (by with_unfolding_all rfl)

theorem derivative_1189_15 : e1189.diff ⟨15, by decide⟩ = e15119 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_15) (congrArg (Expr.smartMul e1188) derivative_71_15)).trans (by with_unfolding_all rfl)

theorem derivative_1190_15 : e1190.diff ⟨15, by decide⟩ = e15120 := (congrArg₂ Expr.smartAdd derivative_1164_15 derivative_1189_15).trans (by with_unfolding_all rfl)

theorem derivative_1191_15 : e1191.diff ⟨15, by decide⟩ = e15123 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_15) (congrArg (Expr.smartMul e1179) derivative_216_15)).trans (by with_unfolding_all rfl)

theorem derivative_1192_15 : e1192.diff ⟨15, by decide⟩ = e15126 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_15) (congrArg (Expr.smartMul e1191) derivative_60_15)).trans (by with_unfolding_all rfl)

theorem derivative_1193_15 : e1193.diff ⟨15, by decide⟩ = e15127 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_15) (congrArg (Expr.smartMul e1172) derivative_42_15)).trans (by with_unfolding_all rfl)

theorem derivative_1194_15 : e1194.diff ⟨15, by decide⟩ = e15128 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_15) (congrArg (Expr.smartMul e1176) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_1195_15 : e1195.diff ⟨15, by decide⟩ = e15129 := (congrArg Expr.smartNeg derivative_1194_15).trans (by with_unfolding_all rfl)

theorem derivative_1196_15 : e1196.diff ⟨15, by decide⟩ = e15130 := (congrArg₂ Expr.smartAdd derivative_1193_15 derivative_1195_15).trans (by with_unfolding_all rfl)

theorem derivative_1197_15 : e1197.diff ⟨15, by decide⟩ = e15133 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_15) (congrArg (Expr.smartMul e1196) derivative_61_15)).trans (by with_unfolding_all rfl)

theorem derivative_1198_15 : e1198.diff ⟨15, by decide⟩ = e15134 := (congrArg₂ Expr.smartAdd derivative_1192_15 derivative_1197_15).trans (by with_unfolding_all rfl)

theorem derivative_1199_15 : e1199.diff ⟨15, by decide⟩ = e15135 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_15) (congrArg (Expr.smartMul e1198) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1200_15 : e1200.diff ⟨15, by decide⟩ = e15136 := (congrArg₂ Expr.smartAdd derivative_1190_15 derivative_1199_15).trans (by with_unfolding_all rfl)

theorem derivative_1201_15 : e1201.diff ⟨15, by decide⟩ = e15139 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_15) (congrArg (Expr.smartMul e1198) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1202_15 : e1202.diff ⟨15, by decide⟩ = e15140 := (congrArg₂ Expr.smartAdd derivative_1201_15 derivative_1201_15).trans (by with_unfolding_all rfl)

theorem derivative_1203_15 : e1203.diff ⟨15, by decide⟩ = e15143 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_15) (congrArg (Expr.smartMul e1202) derivative_226_15)).trans (by with_unfolding_all rfl)

theorem derivative_1204_15 : e1204.diff ⟨15, by decide⟩ = e15146 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_15) (congrArg (Expr.smartMul e1203) derivative_224_15)).trans (by with_unfolding_all rfl)

theorem derivative_1205_15 : e1205.diff ⟨15, by decide⟩ = e15149 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_15) (congrArg (Expr.smartMul e1204) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_1206_15 : e1206.diff ⟨15, by decide⟩ = e15152 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_15) (congrArg (Expr.smartMul e1198) derivative_90_15)).trans (by with_unfolding_all rfl)

theorem derivative_1207_15 : e1207.diff ⟨15, by decide⟩ = e15153 := (congrArg₂ Expr.smartAdd derivative_1205_15 derivative_1206_15).trans (by with_unfolding_all rfl)

theorem derivative_1208_15 : e1208.diff ⟨15, by decide⟩ = e15156 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_15) (congrArg (Expr.smartMul e1207) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_1209_15 : e1209.diff ⟨15, by decide⟩ = e15157 := (congrArg₂ Expr.smartAdd derivative_1208_15 derivative_1208_15).trans (by with_unfolding_all rfl)

theorem derivative_1210_15 : e1210.diff ⟨15, by decide⟩ = e15158 := (congrArg Expr.smartNeg derivative_1209_15).trans (by with_unfolding_all rfl)

theorem derivative_1211_15 : e1211.diff ⟨15, by decide⟩ = e15161 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_15) (congrArg (Expr.smartMul e1210) derivative_221_15)).trans (by with_unfolding_all rfl)

theorem derivative_1212_15 : e1212.diff ⟨15, by decide⟩ = e15164 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_15) (congrArg (Expr.smartMul e1211) derivative_219_15)).trans (by with_unfolding_all rfl)

theorem derivative_1213_15 : e1213.diff ⟨15, by decide⟩ = e15167 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_15) (congrArg (Expr.smartMul e1212) derivative_126_15)).trans (by with_unfolding_all rfl)

theorem derivative_1214_15 : e1214.diff ⟨15, by decide⟩ = e15168 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_15) (congrArg (Expr.smartMul e1207) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1215_15 : e1215.diff ⟨15, by decide⟩ = e15171 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_15) (congrArg (Expr.smartMul e1214) derivative_127_15)).trans (by with_unfolding_all rfl)

theorem derivative_1216_15 : e1216.diff ⟨15, by decide⟩ = e15172 := (congrArg₂ Expr.smartAdd derivative_1213_15 derivative_1215_15).trans (by with_unfolding_all rfl)

theorem derivative_1217_15 : e1217.diff ⟨15, by decide⟩ = e15173 := (congrArg₂ Expr.smartAdd derivative_1200_15 derivative_1216_15).trans (by with_unfolding_all rfl)

theorem derivative_1218_15 : e1218.diff ⟨15, by decide⟩ = e15176 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_15) (congrArg (Expr.smartMul e1217) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1219_15 : e1219.diff ⟨15, by decide⟩ = e15177 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_15) (congrArg (Expr.smartMul e1211) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1220_15 : e1220.diff ⟨15, by decide⟩ = e15178 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_15) (congrArg (Expr.smartMul e1207) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1221_15 : e1221.diff ⟨15, by decide⟩ = e15179 := (congrArg Expr.smartNeg derivative_1220_15).trans (by with_unfolding_all rfl)

theorem derivative_1222_15 : e1222.diff ⟨15, by decide⟩ = e15180 := (congrArg₂ Expr.smartAdd derivative_1219_15 derivative_1221_15).trans (by with_unfolding_all rfl)

theorem derivative_1223_15 : e1223.diff ⟨15, by decide⟩ = e15183 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_15) (congrArg (Expr.smartMul e1222) derivative_111_15)).trans (by with_unfolding_all rfl)

theorem derivative_1224_15 : e1224.diff ⟨15, by decide⟩ = e15184 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_15) (congrArg (Expr.smartMul e1207) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1225_15 : e1225.diff ⟨15, by decide⟩ = e15185 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_15) (congrArg (Expr.smartMul e1211) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1226_15 : e1226.diff ⟨15, by decide⟩ = e15186 := (congrArg₂ Expr.smartAdd derivative_1224_15 derivative_1225_15).trans (by with_unfolding_all rfl)

theorem derivative_1227_15 : e1227.diff ⟨15, by decide⟩ = e15189 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_15) (congrArg (Expr.smartMul e1226) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_1228_15 : e1228.diff ⟨15, by decide⟩ = e15190 := (congrArg₂ Expr.smartAdd derivative_1227_15 derivative_1227_15).trans (by with_unfolding_all rfl)

theorem derivative_1229_15 : e1229.diff ⟨15, by decide⟩ = e15191 := (congrArg Expr.smartNeg derivative_1228_15).trans (by with_unfolding_all rfl)

theorem derivative_1230_15 : e1230.diff ⟨15, by decide⟩ = e15194 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_15) (congrArg (Expr.smartMul e1229) derivative_235_15)).trans (by with_unfolding_all rfl)

theorem derivative_1231_15 : e1231.diff ⟨15, by decide⟩ = e15195 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_15) (congrArg (Expr.smartMul e1230) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1232_15 : e1232.diff ⟨15, by decide⟩ = e15196 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_15) (congrArg (Expr.smartMul e1226) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1233_15 : e1233.diff ⟨15, by decide⟩ = e15197 := (congrArg₂ Expr.smartAdd derivative_1231_15 derivative_1232_15).trans (by with_unfolding_all rfl)

theorem derivative_1234_15 : e1234.diff ⟨15, by decide⟩ = e15200 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_15) (congrArg (Expr.smartMul e1233) derivative_115_15)).trans (by with_unfolding_all rfl)

theorem derivative_1235_15 : e1235.diff ⟨15, by decide⟩ = e15201 := (congrArg₂ Expr.smartAdd derivative_1223_15 derivative_1234_15).trans (by with_unfolding_all rfl)

theorem derivative_1236_15 : e1236.diff ⟨15, by decide⟩ = e15204 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_15) (congrArg (Expr.smartMul e1235) derivative_229_15)).trans (by with_unfolding_all rfl)

theorem derivative_1237_15 : e1237.diff ⟨15, by decide⟩ = e15207 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_15) (congrArg (Expr.smartMul e1236) derivative_122_15)).trans (by with_unfolding_all rfl)

theorem derivative_1238_15 : e1238.diff ⟨15, by decide⟩ = e15210 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_15) (congrArg (Expr.smartMul e1230) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_1239_15 : e1239.diff ⟨15, by decide⟩ = e15213 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_15) (congrArg (Expr.smartMul e1211) derivative_108_15)).trans (by with_unfolding_all rfl)

theorem derivative_1240_15 : e1240.diff ⟨15, by decide⟩ = e15214 := (congrArg₂ Expr.smartAdd derivative_1238_15 derivative_1239_15).trans (by with_unfolding_all rfl)

theorem derivative_1241_15 : e1241.diff ⟨15, by decide⟩ = e15217 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_15) (congrArg (Expr.smartMul e1240) derivative_124_15)).trans (by with_unfolding_all rfl)

theorem derivative_1242_15 : e1242.diff ⟨15, by decide⟩ = e15218 := (congrArg₂ Expr.smartAdd derivative_1237_15 derivative_1241_15).trans (by with_unfolding_all rfl)

theorem derivative_1243_15 : e1243.diff ⟨15, by decide⟩ = e15221 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_15) (congrArg (Expr.smartMul e1242) derivative_129_15)).trans (by with_unfolding_all rfl)

theorem derivative_1244_15 : e1244.diff ⟨15, by decide⟩ = e15222 := (congrArg₂ Expr.smartAdd derivative_1218_15 derivative_1243_15).trans (by with_unfolding_all rfl)

theorem derivative_1245_15 : e1245.diff ⟨15, by decide⟩ = e15225 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_15) (congrArg (Expr.smartMul e1233) derivative_238_15)).trans (by with_unfolding_all rfl)

theorem derivative_1246_15 : e1246.diff ⟨15, by decide⟩ = e15228 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_15) (congrArg (Expr.smartMul e1245) derivative_119_15)).trans (by with_unfolding_all rfl)

theorem derivative_1247_15 : e1247.diff ⟨15, by decide⟩ = e15229 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_15) (congrArg (Expr.smartMul e1226) derivative_101_15)).trans (by with_unfolding_all rfl)

theorem derivative_1248_15 : e1248.diff ⟨15, by decide⟩ = e15230 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_15) (congrArg (Expr.smartMul e1230) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_1249_15 : e1249.diff ⟨15, by decide⟩ = e15231 := (congrArg Expr.smartNeg derivative_1248_15).trans (by with_unfolding_all rfl)

theorem derivative_1250_15 : e1250.diff ⟨15, by decide⟩ = e15232 := (congrArg₂ Expr.smartAdd derivative_1247_15 derivative_1249_15).trans (by with_unfolding_all rfl)

theorem derivative_1251_15 : e1251.diff ⟨15, by decide⟩ = e15235 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_15) (congrArg (Expr.smartMul e1250) derivative_120_15)).trans (by with_unfolding_all rfl)

theorem derivative_1252_15 : e1252.diff ⟨15, by decide⟩ = e15236 := (congrArg₂ Expr.smartAdd derivative_1246_15 derivative_1251_15).trans (by with_unfolding_all rfl)

theorem derivative_1253_15 : e1253.diff ⟨15, by decide⟩ = e15237 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_15) (congrArg (Expr.smartMul e1252) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_1254_15 : e1254.diff ⟨15, by decide⟩ = e15238 := (congrArg₂ Expr.smartAdd derivative_1244_15 derivative_1253_15).trans (by with_unfolding_all rfl)

theorem derivative_1255_15 : e1255.diff ⟨15, by decide⟩ = e15241 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_15) (congrArg (Expr.smartMul e1252) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1256_15 : e1256.diff ⟨15, by decide⟩ = e15242 := (congrArg₂ Expr.smartAdd derivative_1255_15 derivative_1255_15).trans (by with_unfolding_all rfl)

theorem derivative_1257_15 : e1257.diff ⟨15, by decide⟩ = e15245 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_15) (congrArg (Expr.smartMul e1256) derivative_248_15)).trans (by with_unfolding_all rfl)

theorem derivative_1258_15 : e1258.diff ⟨15, by decide⟩ = e15248 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_15) (congrArg (Expr.smartMul e1257) derivative_246_15)).trans (by with_unfolding_all rfl)

theorem derivative_1259_15 : e1259.diff ⟨15, by decide⟩ = e15251 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_15) (congrArg (Expr.smartMul e1258) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_1260_15 : e1260.diff ⟨15, by decide⟩ = e15254 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_15) (congrArg (Expr.smartMul e1252) derivative_147_15)).trans (by with_unfolding_all rfl)

theorem derivative_1261_15 : e1261.diff ⟨15, by decide⟩ = e15255 := (congrArg₂ Expr.smartAdd derivative_1259_15 derivative_1260_15).trans (by with_unfolding_all rfl)

theorem derivative_1262_15 : e1262.diff ⟨15, by decide⟩ = e15258 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_15) (congrArg (Expr.smartMul e1261) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_1263_15 : e1263.diff ⟨15, by decide⟩ = e15259 := (congrArg₂ Expr.smartAdd derivative_1262_15 derivative_1262_15).trans (by with_unfolding_all rfl)

theorem derivative_1264_15 : e1264.diff ⟨15, by decide⟩ = e15260 := (congrArg Expr.smartNeg derivative_1263_15).trans (by with_unfolding_all rfl)

theorem derivative_1265_15 : e1265.diff ⟨15, by decide⟩ = e15263 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_15) (congrArg (Expr.smartMul e1264) derivative_243_15)).trans (by with_unfolding_all rfl)

theorem derivative_1266_15 : e1266.diff ⟨15, by decide⟩ = e15266 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_15) (congrArg (Expr.smartMul e1265) derivative_241_15)).trans (by with_unfolding_all rfl)

theorem derivative_1267_15 : e1267.diff ⟨15, by decide⟩ = e15269 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_15) (congrArg (Expr.smartMul e1266) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_1268_15 : e1268.diff ⟨15, by decide⟩ = e15270 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_15) (congrArg (Expr.smartMul e1261) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_1269_15 : e1269.diff ⟨15, by decide⟩ = e15273 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_15) (congrArg (Expr.smartMul e1268) derivative_184_15)).trans (by with_unfolding_all rfl)

theorem derivative_1270_15 : e1270.diff ⟨15, by decide⟩ = e15274 := (congrArg₂ Expr.smartAdd derivative_1267_15 derivative_1269_15).trans (by with_unfolding_all rfl)

theorem derivative_1271_15 : e1271.diff ⟨15, by decide⟩ = e15275 := (congrArg₂ Expr.smartAdd derivative_1254_15 derivative_1270_15).trans (by with_unfolding_all rfl)

theorem derivative_1272_15 : e1272.diff ⟨15, by decide⟩ = e15278 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_15) (congrArg (Expr.smartMul e1271) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1273_15 : e1273.diff ⟨15, by decide⟩ = e15279 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_15) (congrArg (Expr.smartMul e1265) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1274_15 : e1274.diff ⟨15, by decide⟩ = e15280 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_15) (congrArg (Expr.smartMul e1261) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1275_15 : e1275.diff ⟨15, by decide⟩ = e15281 := (congrArg Expr.smartNeg derivative_1274_15).trans (by with_unfolding_all rfl)

theorem derivative_1276_15 : e1276.diff ⟨15, by decide⟩ = e15282 := (congrArg₂ Expr.smartAdd derivative_1273_15 derivative_1275_15).trans (by with_unfolding_all rfl)

theorem derivative_1277_15 : e1277.diff ⟨15, by decide⟩ = e15285 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_15) (congrArg (Expr.smartMul e1276) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_1278_15 : e1278.diff ⟨15, by decide⟩ = e15286 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_15) (congrArg (Expr.smartMul e1261) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1279_15 : e1279.diff ⟨15, by decide⟩ = e15287 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_15) (congrArg (Expr.smartMul e1265) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1280_15 : e1280.diff ⟨15, by decide⟩ = e15288 := (congrArg₂ Expr.smartAdd derivative_1278_15 derivative_1279_15).trans (by with_unfolding_all rfl)

theorem derivative_1281_15 : e1281.diff ⟨15, by decide⟩ = e15291 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_15) (congrArg (Expr.smartMul e1280) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_1282_15 : e1282.diff ⟨15, by decide⟩ = e15292 := (congrArg₂ Expr.smartAdd derivative_1281_15 derivative_1281_15).trans (by with_unfolding_all rfl)

theorem derivative_1283_15 : e1283.diff ⟨15, by decide⟩ = e15293 := (congrArg Expr.smartNeg derivative_1282_15).trans (by with_unfolding_all rfl)

theorem derivative_1284_15 : e1284.diff ⟨15, by decide⟩ = e15296 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_15) (congrArg (Expr.smartMul e1283) derivative_257_15)).trans (by with_unfolding_all rfl)

theorem derivative_1285_15 : e1285.diff ⟨15, by decide⟩ = e15297 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_15) (congrArg (Expr.smartMul e1284) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1286_15 : e1286.diff ⟨15, by decide⟩ = e15298 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_15) (congrArg (Expr.smartMul e1280) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1287_15 : e1287.diff ⟨15, by decide⟩ = e15299 := (congrArg₂ Expr.smartAdd derivative_1285_15 derivative_1286_15).trans (by with_unfolding_all rfl)

theorem derivative_1288_15 : e1288.diff ⟨15, by decide⟩ = e15302 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_15) (congrArg (Expr.smartMul e1287) derivative_172_15)).trans (by with_unfolding_all rfl)

theorem derivative_1289_15 : e1289.diff ⟨15, by decide⟩ = e15303 := (congrArg₂ Expr.smartAdd derivative_1277_15 derivative_1288_15).trans (by with_unfolding_all rfl)

theorem derivative_1290_15 : e1290.diff ⟨15, by decide⟩ = e15306 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_15) (congrArg (Expr.smartMul e1289) derivative_251_15)).trans (by with_unfolding_all rfl)

theorem derivative_1291_15 : e1291.diff ⟨15, by decide⟩ = e15309 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_15) (congrArg (Expr.smartMul e1290) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_1292_15 : e1292.diff ⟨15, by decide⟩ = e15312 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_15) (congrArg (Expr.smartMul e1284) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_1293_15 : e1293.diff ⟨15, by decide⟩ = e15315 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_15) (congrArg (Expr.smartMul e1265) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_1294_15 : e1294.diff ⟨15, by decide⟩ = e15316 := (congrArg₂ Expr.smartAdd derivative_1292_15 derivative_1293_15).trans (by with_unfolding_all rfl)

theorem derivative_1295_15 : e1295.diff ⟨15, by decide⟩ = e15319 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_15) (congrArg (Expr.smartMul e1294) derivative_181_15)).trans (by with_unfolding_all rfl)

theorem derivative_1296_15 : e1296.diff ⟨15, by decide⟩ = e15320 := (congrArg₂ Expr.smartAdd derivative_1291_15 derivative_1295_15).trans (by with_unfolding_all rfl)

theorem derivative_1297_15 : e1297.diff ⟨15, by decide⟩ = e15323 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_15) (congrArg (Expr.smartMul e1296) derivative_186_15)).trans (by with_unfolding_all rfl)

theorem derivative_1298_15 : e1298.diff ⟨15, by decide⟩ = e15324 := (congrArg₂ Expr.smartAdd derivative_1272_15 derivative_1297_15).trans (by with_unfolding_all rfl)

theorem derivative_1299_15 : e1299.diff ⟨15, by decide⟩ = e15327 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_15) (congrArg (Expr.smartMul e1287) derivative_260_15)).trans (by with_unfolding_all rfl)

theorem derivative_1300_15 : e1300.diff ⟨15, by decide⟩ = e15330 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_15) (congrArg (Expr.smartMul e1299) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_1301_15 : e1301.diff ⟨15, by decide⟩ = e15331 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_15) (congrArg (Expr.smartMul e1280) derivative_158_15)).trans (by with_unfolding_all rfl)

theorem derivative_1302_15 : e1302.diff ⟨15, by decide⟩ = e15332 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_15) (congrArg (Expr.smartMul e1284) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_1303_15 : e1303.diff ⟨15, by decide⟩ = e15333 := (congrArg Expr.smartNeg derivative_1302_15).trans (by with_unfolding_all rfl)

theorem derivative_1304_15 : e1304.diff ⟨15, by decide⟩ = e15334 := (congrArg₂ Expr.smartAdd derivative_1301_15 derivative_1303_15).trans (by with_unfolding_all rfl)

theorem derivative_1305_15 : e1305.diff ⟨15, by decide⟩ = e15337 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_15) (congrArg (Expr.smartMul e1304) derivative_177_15)).trans (by with_unfolding_all rfl)

theorem derivative_1306_15 : e1306.diff ⟨15, by decide⟩ = e15338 := (congrArg₂ Expr.smartAdd derivative_1300_15 derivative_1305_15).trans (by with_unfolding_all rfl)

theorem derivative_1307_15 : e1307.diff ⟨15, by decide⟩ = e15339 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_15) (congrArg (Expr.smartMul e1306) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_1308_15 : e1308.diff ⟨15, by decide⟩ = e15340 := (congrArg₂ Expr.smartAdd derivative_1298_15 derivative_1307_15).trans (by with_unfolding_all rfl)

theorem derivative_194_16 : e194.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_16).trans (by with_unfolding_all rfl)

theorem derivative_1140_16 : e1140.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_194_16)).trans (by with_unfolding_all rfl)

theorem derivative_191_16 : e191.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_16) (congrArg (Expr.smartMul e6) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_192_16 : e192.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_16).trans (by with_unfolding_all rfl)

theorem derivative_193_16 : e193.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_16).trans (by with_unfolding_all rfl)

theorem derivative_1141_16 : e1141.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_16) (congrArg (Expr.smartMul e1140) derivative_193_16)).trans (by with_unfolding_all rfl)

theorem derivative_1142_16 : e1142.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_16) (congrArg (Expr.smartMul e1141) derivative_5_16)).trans (by with_unfolding_all rfl)

theorem derivative_1143_16 : e1143.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_16) (congrArg (Expr.smartMul e2) derivative_6_16)).trans (by with_unfolding_all rfl)

theorem derivative_1144_16 : e1144.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_16) (congrArg (Expr.smartMul e1143) derivative_7_16)).trans (by with_unfolding_all rfl)

theorem derivative_1145_16 : e1145.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_16 derivative_1144_16).trans (by with_unfolding_all rfl)

theorem derivative_1146_16 : e1146.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_16) (congrArg (Expr.smartMul e1145) derivative_10_16)).trans (by with_unfolding_all rfl)

theorem derivative_1147_16 : e1147.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_16) (congrArg (Expr.smartMul e1145) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1148_16 : e1148.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_16 derivative_1147_16).trans (by with_unfolding_all rfl)

theorem derivative_203_16 : e203.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_13_16)).trans (by with_unfolding_all rfl)

theorem derivative_204_16 : e204.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_16).trans (by with_unfolding_all rfl)

theorem derivative_1149_16 : e1149.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_16) (congrArg (Expr.smartMul e1148) derivative_204_16)).trans (by with_unfolding_all rfl)

theorem derivative_200_16 : e200.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_16) (congrArg (Expr.smartMul e30) derivative_30_16)).trans (by with_unfolding_all rfl)

theorem derivative_201_16 : e201.diff ⟨16, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_16).trans (by with_unfolding_all rfl)

theorem derivative_202_16 : e202.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_16).trans (by with_unfolding_all rfl)

theorem derivative_1150_16 : e1150.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_16) (congrArg (Expr.smartMul e1149) derivative_202_16)).trans (by with_unfolding_all rfl)

theorem derivative_1151_16 : e1151.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_16) (congrArg (Expr.smartMul e1150) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_1152_16 : e1152.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_16) (congrArg (Expr.smartMul e1145) derivative_31_16)).trans (by with_unfolding_all rfl)

theorem derivative_1153_16 : e1153.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_16 derivative_1152_16).trans (by with_unfolding_all rfl)

theorem derivative_1154_16 : e1154.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_16) (congrArg (Expr.smartMul e1153) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_1155_16 : e1155.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_16 derivative_1154_16).trans (by with_unfolding_all rfl)

theorem derivative_1156_16 : e1156.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_16).trans (by with_unfolding_all rfl)

theorem derivative_1157_16 : e1157.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_16) (congrArg (Expr.smartMul e1156) derivative_199_16)).trans (by with_unfolding_all rfl)

theorem derivative_1158_16 : e1158.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_16) (congrArg (Expr.smartMul e1157) derivative_197_16)).trans (by with_unfolding_all rfl)

theorem derivative_1159_16 : e1159.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_16) (congrArg (Expr.smartMul e1158) derivative_68_16)).trans (by with_unfolding_all rfl)

theorem derivative_1160_16 : e1160.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_16) (congrArg (Expr.smartMul e1153) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1161_16 : e1161.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_16) (congrArg (Expr.smartMul e1160) derivative_69_16)).trans (by with_unfolding_all rfl)

theorem derivative_1162_16 : e1162.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_16 derivative_1161_16).trans (by with_unfolding_all rfl)

theorem derivative_1163_16 : e1163.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_16 derivative_1162_16).trans (by with_unfolding_all rfl)

theorem derivative_1164_16 : e1164.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_16) (congrArg (Expr.smartMul e1163) derivative_66_16)).trans (by with_unfolding_all rfl)

theorem derivative_1165_16 : e1165.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_16) (congrArg (Expr.smartMul e1157) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1166_16 : e1166.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_16) (congrArg (Expr.smartMul e1153) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1167_16 : e1167.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_16).trans (by with_unfolding_all rfl)

theorem derivative_1168_16 : e1168.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_16 derivative_1167_16).trans (by with_unfolding_all rfl)

theorem derivative_1169_16 : e1169.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_16) (congrArg (Expr.smartMul e1168) derivative_52_16)).trans (by with_unfolding_all rfl)

theorem derivative_1170_16 : e1170.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_16) (congrArg (Expr.smartMul e1153) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1171_16 : e1171.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_16) (congrArg (Expr.smartMul e1157) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1172_16 : e1172.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_16 derivative_1171_16).trans (by with_unfolding_all rfl)

theorem derivative_1173_16 : e1173.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_16) (congrArg (Expr.smartMul e1172) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_1174_16 : e1174.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_16 derivative_1173_16).trans (by with_unfolding_all rfl)

theorem derivative_1175_16 : e1175.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_16).trans (by with_unfolding_all rfl)

theorem derivative_1176_16 : e1176.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_16) (congrArg (Expr.smartMul e1175) derivative_213_16)).trans (by with_unfolding_all rfl)

theorem derivative_1177_16 : e1177.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_16) (congrArg (Expr.smartMul e1176) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1178_16 : e1178.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_16) (congrArg (Expr.smartMul e1172) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1179_16 : e1179.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_16 derivative_1178_16).trans (by with_unfolding_all rfl)

theorem derivative_1180_16 : e1180.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_16) (congrArg (Expr.smartMul e1179) derivative_56_16)).trans (by with_unfolding_all rfl)

theorem derivative_1181_16 : e1181.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_16 derivative_1180_16).trans (by with_unfolding_all rfl)

theorem derivative_1182_16 : e1182.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_16) (congrArg (Expr.smartMul e1181) derivative_207_16)).trans (by with_unfolding_all rfl)

theorem derivative_1183_16 : e1183.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_16) (congrArg (Expr.smartMul e1182) derivative_63_16)).trans (by with_unfolding_all rfl)

theorem derivative_1184_16 : e1184.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_16) (congrArg (Expr.smartMul e1176) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_1185_16 : e1185.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_16) (congrArg (Expr.smartMul e1157) derivative_49_16)).trans (by with_unfolding_all rfl)

theorem derivative_1186_16 : e1186.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_16 derivative_1185_16).trans (by with_unfolding_all rfl)

theorem derivative_1187_16 : e1187.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_16) (congrArg (Expr.smartMul e1186) derivative_65_16)).trans (by with_unfolding_all rfl)

theorem derivative_1188_16 : e1188.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_16 derivative_1187_16).trans (by with_unfolding_all rfl)

theorem derivative_1189_16 : e1189.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_16) (congrArg (Expr.smartMul e1188) derivative_71_16)).trans (by with_unfolding_all rfl)

theorem derivative_1190_16 : e1190.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1164_16 derivative_1189_16).trans (by with_unfolding_all rfl)

theorem derivative_1191_16 : e1191.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_16) (congrArg (Expr.smartMul e1179) derivative_216_16)).trans (by with_unfolding_all rfl)

theorem derivative_1192_16 : e1192.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_16) (congrArg (Expr.smartMul e1191) derivative_60_16)).trans (by with_unfolding_all rfl)

theorem derivative_1193_16 : e1193.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_16) (congrArg (Expr.smartMul e1172) derivative_42_16)).trans (by with_unfolding_all rfl)

theorem derivative_1194_16 : e1194.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_16) (congrArg (Expr.smartMul e1176) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_1195_16 : e1195.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_16).trans (by with_unfolding_all rfl)

theorem derivative_1196_16 : e1196.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_16 derivative_1195_16).trans (by with_unfolding_all rfl)

theorem derivative_1197_16 : e1197.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_16) (congrArg (Expr.smartMul e1196) derivative_61_16)).trans (by with_unfolding_all rfl)

theorem derivative_1198_16 : e1198.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_16 derivative_1197_16).trans (by with_unfolding_all rfl)

theorem derivative_1199_16 : e1199.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_16) (congrArg (Expr.smartMul e1198) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1200_16 : e1200.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1190_16 derivative_1199_16).trans (by with_unfolding_all rfl)

theorem derivative_1201_16 : e1201.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_16) (congrArg (Expr.smartMul e1198) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1202_16 : e1202.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_16 derivative_1201_16).trans (by with_unfolding_all rfl)

theorem derivative_1203_16 : e1203.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_16) (congrArg (Expr.smartMul e1202) derivative_226_16)).trans (by with_unfolding_all rfl)

theorem derivative_1204_16 : e1204.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_16) (congrArg (Expr.smartMul e1203) derivative_224_16)).trans (by with_unfolding_all rfl)

theorem derivative_1205_16 : e1205.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_16) (congrArg (Expr.smartMul e1204) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_1206_16 : e1206.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_16) (congrArg (Expr.smartMul e1198) derivative_90_16)).trans (by with_unfolding_all rfl)

theorem derivative_1207_16 : e1207.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_16 derivative_1206_16).trans (by with_unfolding_all rfl)

theorem derivative_1208_16 : e1208.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_16) (congrArg (Expr.smartMul e1207) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_1209_16 : e1209.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_16 derivative_1208_16).trans (by with_unfolding_all rfl)

theorem derivative_1210_16 : e1210.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_16).trans (by with_unfolding_all rfl)

theorem derivative_1211_16 : e1211.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_16) (congrArg (Expr.smartMul e1210) derivative_221_16)).trans (by with_unfolding_all rfl)

theorem derivative_1212_16 : e1212.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_16) (congrArg (Expr.smartMul e1211) derivative_219_16)).trans (by with_unfolding_all rfl)

theorem derivative_1213_16 : e1213.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_16) (congrArg (Expr.smartMul e1212) derivative_126_16)).trans (by with_unfolding_all rfl)

theorem derivative_1214_16 : e1214.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_16) (congrArg (Expr.smartMul e1207) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1215_16 : e1215.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_16) (congrArg (Expr.smartMul e1214) derivative_127_16)).trans (by with_unfolding_all rfl)

theorem derivative_1216_16 : e1216.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_16 derivative_1215_16).trans (by with_unfolding_all rfl)

theorem derivative_1217_16 : e1217.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1200_16 derivative_1216_16).trans (by with_unfolding_all rfl)

theorem derivative_1218_16 : e1218.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_16) (congrArg (Expr.smartMul e1217) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1219_16 : e1219.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_16) (congrArg (Expr.smartMul e1211) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1220_16 : e1220.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_16) (congrArg (Expr.smartMul e1207) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1221_16 : e1221.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_16).trans (by with_unfolding_all rfl)

theorem derivative_1222_16 : e1222.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_16 derivative_1221_16).trans (by with_unfolding_all rfl)

theorem derivative_1223_16 : e1223.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_16) (congrArg (Expr.smartMul e1222) derivative_111_16)).trans (by with_unfolding_all rfl)

theorem derivative_1224_16 : e1224.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_16) (congrArg (Expr.smartMul e1207) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1225_16 : e1225.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_16) (congrArg (Expr.smartMul e1211) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1226_16 : e1226.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_16 derivative_1225_16).trans (by with_unfolding_all rfl)

theorem derivative_1227_16 : e1227.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_16) (congrArg (Expr.smartMul e1226) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_1228_16 : e1228.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_16 derivative_1227_16).trans (by with_unfolding_all rfl)

theorem derivative_1229_16 : e1229.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_16).trans (by with_unfolding_all rfl)

theorem derivative_1230_16 : e1230.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_16) (congrArg (Expr.smartMul e1229) derivative_235_16)).trans (by with_unfolding_all rfl)

theorem derivative_1231_16 : e1231.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_16) (congrArg (Expr.smartMul e1230) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1232_16 : e1232.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_16) (congrArg (Expr.smartMul e1226) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1233_16 : e1233.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_16 derivative_1232_16).trans (by with_unfolding_all rfl)

theorem derivative_1234_16 : e1234.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_16) (congrArg (Expr.smartMul e1233) derivative_115_16)).trans (by with_unfolding_all rfl)

theorem derivative_1235_16 : e1235.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_16 derivative_1234_16).trans (by with_unfolding_all rfl)

theorem derivative_1236_16 : e1236.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_16) (congrArg (Expr.smartMul e1235) derivative_229_16)).trans (by with_unfolding_all rfl)

theorem derivative_1237_16 : e1237.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_16) (congrArg (Expr.smartMul e1236) derivative_122_16)).trans (by with_unfolding_all rfl)

theorem derivative_1238_16 : e1238.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_16) (congrArg (Expr.smartMul e1230) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_1239_16 : e1239.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_16) (congrArg (Expr.smartMul e1211) derivative_108_16)).trans (by with_unfolding_all rfl)

theorem derivative_1240_16 : e1240.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_16 derivative_1239_16).trans (by with_unfolding_all rfl)

theorem derivative_1241_16 : e1241.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_16) (congrArg (Expr.smartMul e1240) derivative_124_16)).trans (by with_unfolding_all rfl)

theorem derivative_1242_16 : e1242.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_16 derivative_1241_16).trans (by with_unfolding_all rfl)

theorem derivative_1243_16 : e1243.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_16) (congrArg (Expr.smartMul e1242) derivative_129_16)).trans (by with_unfolding_all rfl)

theorem derivative_1244_16 : e1244.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1218_16 derivative_1243_16).trans (by with_unfolding_all rfl)

theorem derivative_1245_16 : e1245.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_16) (congrArg (Expr.smartMul e1233) derivative_238_16)).trans (by with_unfolding_all rfl)

theorem derivative_1246_16 : e1246.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_16) (congrArg (Expr.smartMul e1245) derivative_119_16)).trans (by with_unfolding_all rfl)

theorem derivative_1247_16 : e1247.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_16) (congrArg (Expr.smartMul e1226) derivative_101_16)).trans (by with_unfolding_all rfl)

theorem derivative_1248_16 : e1248.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_16) (congrArg (Expr.smartMul e1230) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_1249_16 : e1249.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_16).trans (by with_unfolding_all rfl)

theorem derivative_1250_16 : e1250.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_16 derivative_1249_16).trans (by with_unfolding_all rfl)

theorem derivative_1251_16 : e1251.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_16) (congrArg (Expr.smartMul e1250) derivative_120_16)).trans (by with_unfolding_all rfl)

theorem derivative_1252_16 : e1252.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_16 derivative_1251_16).trans (by with_unfolding_all rfl)

theorem derivative_1253_16 : e1253.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_16) (congrArg (Expr.smartMul e1252) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_1254_16 : e1254.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1244_16 derivative_1253_16).trans (by with_unfolding_all rfl)

theorem derivative_1255_16 : e1255.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_16) (congrArg (Expr.smartMul e1252) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1256_16 : e1256.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_16 derivative_1255_16).trans (by with_unfolding_all rfl)

theorem derivative_1257_16 : e1257.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_16) (congrArg (Expr.smartMul e1256) derivative_248_16)).trans (by with_unfolding_all rfl)

theorem derivative_1258_16 : e1258.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_16) (congrArg (Expr.smartMul e1257) derivative_246_16)).trans (by with_unfolding_all rfl)

theorem derivative_1259_16 : e1259.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_16) (congrArg (Expr.smartMul e1258) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_1260_16 : e1260.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_16) (congrArg (Expr.smartMul e1252) derivative_147_16)).trans (by with_unfolding_all rfl)

theorem derivative_1261_16 : e1261.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_16 derivative_1260_16).trans (by with_unfolding_all rfl)

theorem derivative_1262_16 : e1262.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_16) (congrArg (Expr.smartMul e1261) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_1263_16 : e1263.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_16 derivative_1262_16).trans (by with_unfolding_all rfl)

theorem derivative_1264_16 : e1264.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_16).trans (by with_unfolding_all rfl)

theorem derivative_1265_16 : e1265.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_16) (congrArg (Expr.smartMul e1264) derivative_243_16)).trans (by with_unfolding_all rfl)

theorem derivative_1266_16 : e1266.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_16) (congrArg (Expr.smartMul e1265) derivative_241_16)).trans (by with_unfolding_all rfl)

theorem derivative_1267_16 : e1267.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_16) (congrArg (Expr.smartMul e1266) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_1268_16 : e1268.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_16) (congrArg (Expr.smartMul e1261) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_1269_16 : e1269.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_16) (congrArg (Expr.smartMul e1268) derivative_184_16)).trans (by with_unfolding_all rfl)

theorem derivative_1270_16 : e1270.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_16 derivative_1269_16).trans (by with_unfolding_all rfl)

theorem derivative_1271_16 : e1271.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1254_16 derivative_1270_16).trans (by with_unfolding_all rfl)

theorem derivative_1272_16 : e1272.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_16) (congrArg (Expr.smartMul e1271) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1273_16 : e1273.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_16) (congrArg (Expr.smartMul e1265) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1274_16 : e1274.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_16) (congrArg (Expr.smartMul e1261) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1275_16 : e1275.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_16).trans (by with_unfolding_all rfl)

theorem derivative_1276_16 : e1276.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_16 derivative_1275_16).trans (by with_unfolding_all rfl)

theorem derivative_1277_16 : e1277.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_16) (congrArg (Expr.smartMul e1276) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_1278_16 : e1278.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_16) (congrArg (Expr.smartMul e1261) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1279_16 : e1279.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_16) (congrArg (Expr.smartMul e1265) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1280_16 : e1280.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_16 derivative_1279_16).trans (by with_unfolding_all rfl)

theorem derivative_1281_16 : e1281.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_16) (congrArg (Expr.smartMul e1280) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_1282_16 : e1282.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_16 derivative_1281_16).trans (by with_unfolding_all rfl)

theorem derivative_1283_16 : e1283.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_16).trans (by with_unfolding_all rfl)

theorem derivative_1284_16 : e1284.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_16) (congrArg (Expr.smartMul e1283) derivative_257_16)).trans (by with_unfolding_all rfl)

theorem derivative_1285_16 : e1285.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_16) (congrArg (Expr.smartMul e1284) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1286_16 : e1286.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_16) (congrArg (Expr.smartMul e1280) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1287_16 : e1287.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_16 derivative_1286_16).trans (by with_unfolding_all rfl)

theorem derivative_1288_16 : e1288.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_16) (congrArg (Expr.smartMul e1287) derivative_172_16)).trans (by with_unfolding_all rfl)

theorem derivative_1289_16 : e1289.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_16 derivative_1288_16).trans (by with_unfolding_all rfl)

theorem derivative_1290_16 : e1290.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_16) (congrArg (Expr.smartMul e1289) derivative_251_16)).trans (by with_unfolding_all rfl)

theorem derivative_1291_16 : e1291.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_16) (congrArg (Expr.smartMul e1290) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_1292_16 : e1292.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_16) (congrArg (Expr.smartMul e1284) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_1293_16 : e1293.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_16) (congrArg (Expr.smartMul e1265) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_1294_16 : e1294.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_16 derivative_1293_16).trans (by with_unfolding_all rfl)

theorem derivative_1295_16 : e1295.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_16) (congrArg (Expr.smartMul e1294) derivative_181_16)).trans (by with_unfolding_all rfl)

theorem derivative_1296_16 : e1296.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_16 derivative_1295_16).trans (by with_unfolding_all rfl)

theorem derivative_1297_16 : e1297.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_16) (congrArg (Expr.smartMul e1296) derivative_186_16)).trans (by with_unfolding_all rfl)

theorem derivative_1298_16 : e1298.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1272_16 derivative_1297_16).trans (by with_unfolding_all rfl)

theorem derivative_1299_16 : e1299.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_16) (congrArg (Expr.smartMul e1287) derivative_260_16)).trans (by with_unfolding_all rfl)

theorem derivative_1300_16 : e1300.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_16) (congrArg (Expr.smartMul e1299) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_1301_16 : e1301.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_16) (congrArg (Expr.smartMul e1280) derivative_158_16)).trans (by with_unfolding_all rfl)

theorem derivative_1302_16 : e1302.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_16) (congrArg (Expr.smartMul e1284) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_1303_16 : e1303.diff ⟨16, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_16).trans (by with_unfolding_all rfl)

theorem derivative_1304_16 : e1304.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_16 derivative_1303_16).trans (by with_unfolding_all rfl)

theorem derivative_1305_16 : e1305.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_16) (congrArg (Expr.smartMul e1304) derivative_177_16)).trans (by with_unfolding_all rfl)

theorem derivative_1306_16 : e1306.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_16 derivative_1305_16).trans (by with_unfolding_all rfl)

theorem derivative_1307_16 : e1307.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_16) (congrArg (Expr.smartMul e1306) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_1308_16 : e1308.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1298_16 derivative_1307_16).trans (by with_unfolding_all rfl)

theorem derivative_194_17 : e194.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_5_17).trans (by with_unfolding_all rfl)

theorem derivative_1140_17 : e1140.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e194) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_194_17)).trans (by with_unfolding_all rfl)

theorem derivative_191_17 : e191.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_6_17) (congrArg (Expr.smartMul e6) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_192_17 : e192.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e191 e191)))) derivative_191_17).trans (by with_unfolding_all rfl)

theorem derivative_193_17 : e193.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_192_17).trans (by with_unfolding_all rfl)

theorem derivative_1141_17 : e1141.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e193) derivative_1140_17) (congrArg (Expr.smartMul e1140) derivative_193_17)).trans (by with_unfolding_all rfl)

theorem derivative_1142_17 : e1142.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_1141_17) (congrArg (Expr.smartMul e1141) derivative_5_17)).trans (by with_unfolding_all rfl)

theorem derivative_1143_17 : e1143.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e6) derivative_2_17) (congrArg (Expr.smartMul e2) derivative_6_17)).trans (by with_unfolding_all rfl)

theorem derivative_1144_17 : e1144.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e7) derivative_1143_17) (congrArg (Expr.smartMul e1143) derivative_7_17)).trans (by with_unfolding_all rfl)

theorem derivative_1145_17 : e1145.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1142_17 derivative_1144_17).trans (by with_unfolding_all rfl)

theorem derivative_1146_17 : e1146.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_1145_17) (congrArg (Expr.smartMul e1145) derivative_10_17)).trans (by with_unfolding_all rfl)

theorem derivative_1147_17 : e1147.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1145_17) (congrArg (Expr.smartMul e1145) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1148_17 : e1148.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1147_17 derivative_1147_17).trans (by with_unfolding_all rfl)

theorem derivative_203_17 : e203.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_13_17)).trans (by with_unfolding_all rfl)

theorem derivative_204_17 : e204.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e203 e203)))) derivative_203_17).trans (by with_unfolding_all rfl)

theorem derivative_1149_17 : e1149.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e204) derivative_1148_17) (congrArg (Expr.smartMul e1148) derivative_204_17)).trans (by with_unfolding_all rfl)

theorem derivative_200_17 : e200.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e30) derivative_30_17) (congrArg (Expr.smartMul e30) derivative_30_17)).trans (by with_unfolding_all rfl)

theorem derivative_201_17 : e201.diff ⟨17, by decide⟩ = e16 := (congrArg (Expr.smartMul (.neg (.inv (.mul e200 e200)))) derivative_200_17).trans (by with_unfolding_all rfl)

theorem derivative_202_17 : e202.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_201_17).trans (by with_unfolding_all rfl)

theorem derivative_1150_17 : e1150.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e202) derivative_1149_17) (congrArg (Expr.smartMul e1149) derivative_202_17)).trans (by with_unfolding_all rfl)

theorem derivative_1151_17 : e1151.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_1150_17) (congrArg (Expr.smartMul e1150) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_1152_17 : e1152.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e31) derivative_1145_17) (congrArg (Expr.smartMul e1145) derivative_31_17)).trans (by with_unfolding_all rfl)

theorem derivative_1153_17 : e1153.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1151_17 derivative_1152_17).trans (by with_unfolding_all rfl)

theorem derivative_1154_17 : e1154.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_1153_17) (congrArg (Expr.smartMul e1153) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_1155_17 : e1155.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1154_17 derivative_1154_17).trans (by with_unfolding_all rfl)

theorem derivative_1156_17 : e1156.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1155_17).trans (by with_unfolding_all rfl)

theorem derivative_1157_17 : e1157.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e199) derivative_1156_17) (congrArg (Expr.smartMul e1156) derivative_199_17)).trans (by with_unfolding_all rfl)

theorem derivative_1158_17 : e1158.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e197) derivative_1157_17) (congrArg (Expr.smartMul e1157) derivative_197_17)).trans (by with_unfolding_all rfl)

theorem derivative_1159_17 : e1159.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_1158_17) (congrArg (Expr.smartMul e1158) derivative_68_17)).trans (by with_unfolding_all rfl)

theorem derivative_1160_17 : e1160.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1153_17) (congrArg (Expr.smartMul e1153) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1161_17 : e1161.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e69) derivative_1160_17) (congrArg (Expr.smartMul e1160) derivative_69_17)).trans (by with_unfolding_all rfl)

theorem derivative_1162_17 : e1162.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1159_17 derivative_1161_17).trans (by with_unfolding_all rfl)

theorem derivative_1163_17 : e1163.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1146_17 derivative_1162_17).trans (by with_unfolding_all rfl)

theorem derivative_1164_17 : e1164.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_1163_17) (congrArg (Expr.smartMul e1163) derivative_66_17)).trans (by with_unfolding_all rfl)

theorem derivative_1165_17 : e1165.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1157_17) (congrArg (Expr.smartMul e1157) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1166_17 : e1166.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1153_17) (congrArg (Expr.smartMul e1153) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1167_17 : e1167.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1166_17).trans (by with_unfolding_all rfl)

theorem derivative_1168_17 : e1168.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1165_17 derivative_1167_17).trans (by with_unfolding_all rfl)

theorem derivative_1169_17 : e1169.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_1168_17) (congrArg (Expr.smartMul e1168) derivative_52_17)).trans (by with_unfolding_all rfl)

theorem derivative_1170_17 : e1170.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1153_17) (congrArg (Expr.smartMul e1153) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1171_17 : e1171.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1157_17) (congrArg (Expr.smartMul e1157) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1172_17 : e1172.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1170_17 derivative_1171_17).trans (by with_unfolding_all rfl)

theorem derivative_1173_17 : e1173.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_1172_17) (congrArg (Expr.smartMul e1172) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_1174_17 : e1174.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1173_17 derivative_1173_17).trans (by with_unfolding_all rfl)

theorem derivative_1175_17 : e1175.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1174_17).trans (by with_unfolding_all rfl)

theorem derivative_1176_17 : e1176.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e213) derivative_1175_17) (congrArg (Expr.smartMul e1175) derivative_213_17)).trans (by with_unfolding_all rfl)

theorem derivative_1177_17 : e1177.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1176_17) (congrArg (Expr.smartMul e1176) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1178_17 : e1178.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1172_17) (congrArg (Expr.smartMul e1172) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1179_17 : e1179.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1177_17 derivative_1178_17).trans (by with_unfolding_all rfl)

theorem derivative_1180_17 : e1180.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e56) derivative_1179_17) (congrArg (Expr.smartMul e1179) derivative_56_17)).trans (by with_unfolding_all rfl)

theorem derivative_1181_17 : e1181.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1169_17 derivative_1180_17).trans (by with_unfolding_all rfl)

theorem derivative_1182_17 : e1182.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e207) derivative_1181_17) (congrArg (Expr.smartMul e1181) derivative_207_17)).trans (by with_unfolding_all rfl)

theorem derivative_1183_17 : e1183.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_1182_17) (congrArg (Expr.smartMul e1182) derivative_63_17)).trans (by with_unfolding_all rfl)

theorem derivative_1184_17 : e1184.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_1176_17) (congrArg (Expr.smartMul e1176) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_1185_17 : e1185.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_1157_17) (congrArg (Expr.smartMul e1157) derivative_49_17)).trans (by with_unfolding_all rfl)

theorem derivative_1186_17 : e1186.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1184_17 derivative_1185_17).trans (by with_unfolding_all rfl)

theorem derivative_1187_17 : e1187.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e65) derivative_1186_17) (congrArg (Expr.smartMul e1186) derivative_65_17)).trans (by with_unfolding_all rfl)

theorem derivative_1188_17 : e1188.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1183_17 derivative_1187_17).trans (by with_unfolding_all rfl)

theorem derivative_1189_17 : e1189.diff ⟨17, by decide⟩ = e1188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e71) derivative_1188_17) (congrArg (Expr.smartMul e1188) derivative_71_17)).trans (by with_unfolding_all rfl)

theorem derivative_1190_17 : e1190.diff ⟨17, by decide⟩ = e1188 := (congrArg₂ Expr.smartAdd derivative_1164_17 derivative_1189_17).trans (by with_unfolding_all rfl)

theorem derivative_1191_17 : e1191.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e216) derivative_1179_17) (congrArg (Expr.smartMul e1179) derivative_216_17)).trans (by with_unfolding_all rfl)

theorem derivative_1192_17 : e1192.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_1191_17) (congrArg (Expr.smartMul e1191) derivative_60_17)).trans (by with_unfolding_all rfl)

theorem derivative_1193_17 : e1193.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e42) derivative_1172_17) (congrArg (Expr.smartMul e1172) derivative_42_17)).trans (by with_unfolding_all rfl)

theorem derivative_1194_17 : e1194.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_1176_17) (congrArg (Expr.smartMul e1176) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_1195_17 : e1195.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1194_17).trans (by with_unfolding_all rfl)

theorem derivative_1196_17 : e1196.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1193_17 derivative_1195_17).trans (by with_unfolding_all rfl)

theorem derivative_1197_17 : e1197.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e61) derivative_1196_17) (congrArg (Expr.smartMul e1196) derivative_61_17)).trans (by with_unfolding_all rfl)

theorem derivative_1198_17 : e1198.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1192_17 derivative_1197_17).trans (by with_unfolding_all rfl)

theorem derivative_1199_17 : e1199.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1198_17) (congrArg (Expr.smartMul e1198) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1200_17 : e1200.diff ⟨17, by decide⟩ = e1188 := (congrArg₂ Expr.smartAdd derivative_1190_17 derivative_1199_17).trans (by with_unfolding_all rfl)

theorem derivative_1201_17 : e1201.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1198_17) (congrArg (Expr.smartMul e1198) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1202_17 : e1202.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1201_17 derivative_1201_17).trans (by with_unfolding_all rfl)

theorem derivative_1203_17 : e1203.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e226) derivative_1202_17) (congrArg (Expr.smartMul e1202) derivative_226_17)).trans (by with_unfolding_all rfl)

theorem derivative_1204_17 : e1204.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e224) derivative_1203_17) (congrArg (Expr.smartMul e1203) derivative_224_17)).trans (by with_unfolding_all rfl)

theorem derivative_1205_17 : e1205.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_1204_17) (congrArg (Expr.smartMul e1204) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_1206_17 : e1206.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e90) derivative_1198_17) (congrArg (Expr.smartMul e1198) derivative_90_17)).trans (by with_unfolding_all rfl)

theorem derivative_1207_17 : e1207.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1205_17 derivative_1206_17).trans (by with_unfolding_all rfl)

theorem derivative_1208_17 : e1208.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_1207_17) (congrArg (Expr.smartMul e1207) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_1209_17 : e1209.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1208_17 derivative_1208_17).trans (by with_unfolding_all rfl)

theorem derivative_1210_17 : e1210.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1209_17).trans (by with_unfolding_all rfl)

theorem derivative_1211_17 : e1211.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e221) derivative_1210_17) (congrArg (Expr.smartMul e1210) derivative_221_17)).trans (by with_unfolding_all rfl)

theorem derivative_1212_17 : e1212.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e219) derivative_1211_17) (congrArg (Expr.smartMul e1211) derivative_219_17)).trans (by with_unfolding_all rfl)

theorem derivative_1213_17 : e1213.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_1212_17) (congrArg (Expr.smartMul e1212) derivative_126_17)).trans (by with_unfolding_all rfl)

theorem derivative_1214_17 : e1214.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1207_17) (congrArg (Expr.smartMul e1207) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1215_17 : e1215.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e127) derivative_1214_17) (congrArg (Expr.smartMul e1214) derivative_127_17)).trans (by with_unfolding_all rfl)

theorem derivative_1216_17 : e1216.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1213_17 derivative_1215_17).trans (by with_unfolding_all rfl)

theorem derivative_1217_17 : e1217.diff ⟨17, by decide⟩ = e1188 := (congrArg₂ Expr.smartAdd derivative_1200_17 derivative_1216_17).trans (by with_unfolding_all rfl)

theorem derivative_1218_17 : e1218.diff ⟨17, by decide⟩ = e15341 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_1217_17) (congrArg (Expr.smartMul e1217) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1219_17 : e1219.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1211_17) (congrArg (Expr.smartMul e1211) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1220_17 : e1220.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1207_17) (congrArg (Expr.smartMul e1207) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1221_17 : e1221.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1220_17).trans (by with_unfolding_all rfl)

theorem derivative_1222_17 : e1222.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1219_17 derivative_1221_17).trans (by with_unfolding_all rfl)

theorem derivative_1223_17 : e1223.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_1222_17) (congrArg (Expr.smartMul e1222) derivative_111_17)).trans (by with_unfolding_all rfl)

theorem derivative_1224_17 : e1224.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1207_17) (congrArg (Expr.smartMul e1207) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1225_17 : e1225.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1211_17) (congrArg (Expr.smartMul e1211) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1226_17 : e1226.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1224_17 derivative_1225_17).trans (by with_unfolding_all rfl)

theorem derivative_1227_17 : e1227.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_1226_17) (congrArg (Expr.smartMul e1226) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_1228_17 : e1228.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1227_17 derivative_1227_17).trans (by with_unfolding_all rfl)

theorem derivative_1229_17 : e1229.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1228_17).trans (by with_unfolding_all rfl)

theorem derivative_1230_17 : e1230.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e235) derivative_1229_17) (congrArg (Expr.smartMul e1229) derivative_235_17)).trans (by with_unfolding_all rfl)

theorem derivative_1231_17 : e1231.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1230_17) (congrArg (Expr.smartMul e1230) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1232_17 : e1232.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1226_17) (congrArg (Expr.smartMul e1226) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1233_17 : e1233.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1231_17 derivative_1232_17).trans (by with_unfolding_all rfl)

theorem derivative_1234_17 : e1234.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e115) derivative_1233_17) (congrArg (Expr.smartMul e1233) derivative_115_17)).trans (by with_unfolding_all rfl)

theorem derivative_1235_17 : e1235.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1223_17 derivative_1234_17).trans (by with_unfolding_all rfl)

theorem derivative_1236_17 : e1236.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e229) derivative_1235_17) (congrArg (Expr.smartMul e1235) derivative_229_17)).trans (by with_unfolding_all rfl)

theorem derivative_1237_17 : e1237.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_1236_17) (congrArg (Expr.smartMul e1236) derivative_122_17)).trans (by with_unfolding_all rfl)

theorem derivative_1238_17 : e1238.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_1230_17) (congrArg (Expr.smartMul e1230) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_1239_17 : e1239.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_1211_17) (congrArg (Expr.smartMul e1211) derivative_108_17)).trans (by with_unfolding_all rfl)

theorem derivative_1240_17 : e1240.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1238_17 derivative_1239_17).trans (by with_unfolding_all rfl)

theorem derivative_1241_17 : e1241.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e124) derivative_1240_17) (congrArg (Expr.smartMul e1240) derivative_124_17)).trans (by with_unfolding_all rfl)

theorem derivative_1242_17 : e1242.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1237_17 derivative_1241_17).trans (by with_unfolding_all rfl)

theorem derivative_1243_17 : e1243.diff ⟨17, by decide⟩ = e15342 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e129) derivative_1242_17) (congrArg (Expr.smartMul e1242) derivative_129_17)).trans (by with_unfolding_all rfl)

theorem derivative_1244_17 : e1244.diff ⟨17, by decide⟩ = e15343 := (congrArg₂ Expr.smartAdd derivative_1218_17 derivative_1243_17).trans (by with_unfolding_all rfl)

theorem derivative_1245_17 : e1245.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e238) derivative_1233_17) (congrArg (Expr.smartMul e1233) derivative_238_17)).trans (by with_unfolding_all rfl)

theorem derivative_1246_17 : e1246.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_1245_17) (congrArg (Expr.smartMul e1245) derivative_119_17)).trans (by with_unfolding_all rfl)

theorem derivative_1247_17 : e1247.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e101) derivative_1226_17) (congrArg (Expr.smartMul e1226) derivative_101_17)).trans (by with_unfolding_all rfl)

theorem derivative_1248_17 : e1248.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_1230_17) (congrArg (Expr.smartMul e1230) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_1249_17 : e1249.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1248_17).trans (by with_unfolding_all rfl)

theorem derivative_1250_17 : e1250.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1247_17 derivative_1249_17).trans (by with_unfolding_all rfl)

theorem derivative_1251_17 : e1251.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e120) derivative_1250_17) (congrArg (Expr.smartMul e1250) derivative_120_17)).trans (by with_unfolding_all rfl)

theorem derivative_1252_17 : e1252.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1246_17 derivative_1251_17).trans (by with_unfolding_all rfl)

theorem derivative_1253_17 : e1253.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_1252_17) (congrArg (Expr.smartMul e1252) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_1254_17 : e1254.diff ⟨17, by decide⟩ = e15343 := (congrArg₂ Expr.smartAdd derivative_1244_17 derivative_1253_17).trans (by with_unfolding_all rfl)

theorem derivative_1255_17 : e1255.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1252_17) (congrArg (Expr.smartMul e1252) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1256_17 : e1256.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1255_17 derivative_1255_17).trans (by with_unfolding_all rfl)

theorem derivative_1257_17 : e1257.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e248) derivative_1256_17) (congrArg (Expr.smartMul e1256) derivative_248_17)).trans (by with_unfolding_all rfl)

theorem derivative_1258_17 : e1258.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e246) derivative_1257_17) (congrArg (Expr.smartMul e1257) derivative_246_17)).trans (by with_unfolding_all rfl)

theorem derivative_1259_17 : e1259.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_1258_17) (congrArg (Expr.smartMul e1258) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_1260_17 : e1260.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e147) derivative_1252_17) (congrArg (Expr.smartMul e1252) derivative_147_17)).trans (by with_unfolding_all rfl)

theorem derivative_1261_17 : e1261.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1259_17 derivative_1260_17).trans (by with_unfolding_all rfl)

theorem derivative_1262_17 : e1262.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_1261_17) (congrArg (Expr.smartMul e1261) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_1263_17 : e1263.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1262_17 derivative_1262_17).trans (by with_unfolding_all rfl)

theorem derivative_1264_17 : e1264.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1263_17).trans (by with_unfolding_all rfl)

theorem derivative_1265_17 : e1265.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e243) derivative_1264_17) (congrArg (Expr.smartMul e1264) derivative_243_17)).trans (by with_unfolding_all rfl)

theorem derivative_1266_17 : e1266.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e241) derivative_1265_17) (congrArg (Expr.smartMul e1265) derivative_241_17)).trans (by with_unfolding_all rfl)

theorem derivative_1267_17 : e1267.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_1266_17) (congrArg (Expr.smartMul e1266) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_1268_17 : e1268.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_1261_17) (congrArg (Expr.smartMul e1261) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_1269_17 : e1269.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e184) derivative_1268_17) (congrArg (Expr.smartMul e1268) derivative_184_17)).trans (by with_unfolding_all rfl)

theorem derivative_1270_17 : e1270.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1267_17 derivative_1269_17).trans (by with_unfolding_all rfl)

theorem derivative_1271_17 : e1271.diff ⟨17, by decide⟩ = e15343 := (congrArg₂ Expr.smartAdd derivative_1254_17 derivative_1270_17).trans (by with_unfolding_all rfl)

theorem derivative_1272_17 : e1272.diff ⟨17, by decide⟩ = e15344 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1271_17) (congrArg (Expr.smartMul e1271) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_1273_17 : e1273.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1265_17) (congrArg (Expr.smartMul e1265) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1274_17 : e1274.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1261_17) (congrArg (Expr.smartMul e1261) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1275_17 : e1275.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1274_17).trans (by with_unfolding_all rfl)

theorem derivative_1276_17 : e1276.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1273_17 derivative_1275_17).trans (by with_unfolding_all rfl)

theorem derivative_1277_17 : e1277.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_1276_17) (congrArg (Expr.smartMul e1276) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_1278_17 : e1278.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1261_17) (congrArg (Expr.smartMul e1261) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1279_17 : e1279.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1265_17) (congrArg (Expr.smartMul e1265) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1280_17 : e1280.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1278_17 derivative_1279_17).trans (by with_unfolding_all rfl)

theorem derivative_1281_17 : e1281.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_1280_17) (congrArg (Expr.smartMul e1280) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_1282_17 : e1282.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1281_17 derivative_1281_17).trans (by with_unfolding_all rfl)

theorem derivative_1283_17 : e1283.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1282_17).trans (by with_unfolding_all rfl)

theorem derivative_1284_17 : e1284.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e257) derivative_1283_17) (congrArg (Expr.smartMul e1283) derivative_257_17)).trans (by with_unfolding_all rfl)

theorem derivative_1285_17 : e1285.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1284_17) (congrArg (Expr.smartMul e1284) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1286_17 : e1286.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1280_17) (congrArg (Expr.smartMul e1280) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1287_17 : e1287.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1285_17 derivative_1286_17).trans (by with_unfolding_all rfl)

theorem derivative_1288_17 : e1288.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e172) derivative_1287_17) (congrArg (Expr.smartMul e1287) derivative_172_17)).trans (by with_unfolding_all rfl)

theorem derivative_1289_17 : e1289.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1277_17 derivative_1288_17).trans (by with_unfolding_all rfl)

theorem derivative_1290_17 : e1290.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e251) derivative_1289_17) (congrArg (Expr.smartMul e1289) derivative_251_17)).trans (by with_unfolding_all rfl)

theorem derivative_1291_17 : e1291.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_1290_17) (congrArg (Expr.smartMul e1290) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_1292_17 : e1292.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_1284_17) (congrArg (Expr.smartMul e1284) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_1293_17 : e1293.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_1265_17) (congrArg (Expr.smartMul e1265) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_1294_17 : e1294.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1292_17 derivative_1293_17).trans (by with_unfolding_all rfl)

theorem derivative_1295_17 : e1295.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e181) derivative_1294_17) (congrArg (Expr.smartMul e1294) derivative_181_17)).trans (by with_unfolding_all rfl)

theorem derivative_1296_17 : e1296.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1291_17 derivative_1295_17).trans (by with_unfolding_all rfl)

theorem derivative_1297_17 : e1297.diff ⟨17, by decide⟩ = e15345 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e186) derivative_1296_17) (congrArg (Expr.smartMul e1296) derivative_186_17)).trans (by with_unfolding_all rfl)

theorem derivative_1298_17 : e1298.diff ⟨17, by decide⟩ = e15346 := (congrArg₂ Expr.smartAdd derivative_1272_17 derivative_1297_17).trans (by with_unfolding_all rfl)

theorem derivative_1299_17 : e1299.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e260) derivative_1287_17) (congrArg (Expr.smartMul e1287) derivative_260_17)).trans (by with_unfolding_all rfl)

theorem derivative_1300_17 : e1300.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_1299_17) (congrArg (Expr.smartMul e1299) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_1301_17 : e1301.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e158) derivative_1280_17) (congrArg (Expr.smartMul e1280) derivative_158_17)).trans (by with_unfolding_all rfl)

theorem derivative_1302_17 : e1302.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_1284_17) (congrArg (Expr.smartMul e1284) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_1303_17 : e1303.diff ⟨17, by decide⟩ = e16 := (congrArg Expr.smartNeg derivative_1302_17).trans (by with_unfolding_all rfl)

theorem derivative_1304_17 : e1304.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1301_17 derivative_1303_17).trans (by with_unfolding_all rfl)

theorem derivative_1305_17 : e1305.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e177) derivative_1304_17) (congrArg (Expr.smartMul e1304) derivative_177_17)).trans (by with_unfolding_all rfl)

theorem derivative_1306_17 : e1306.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd derivative_1300_17 derivative_1305_17).trans (by with_unfolding_all rfl)

theorem derivative_1307_17 : e1307.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_1306_17) (congrArg (Expr.smartMul e1306) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_1308_17 : e1308.diff ⟨17, by decide⟩ = e15346 := (congrArg₂ Expr.smartAdd derivative_1298_17 derivative_1307_17).trans (by with_unfolding_all rfl)

theorem derivative_1309_0 : e1309.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_0) (congrArg (Expr.smartMul e66) derivative_125_0)).trans (by with_unfolding_all rfl)

theorem derivative_1310_0 : e1310.diff ⟨0, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_0) (congrArg (Expr.smartMul e1309) derivative_182_0)).trans (by with_unfolding_all rfl)

theorem derivative_1309_1 : e1309.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_1) (congrArg (Expr.smartMul e66) derivative_125_1)).trans (by with_unfolding_all rfl)

theorem derivative_1310_1 : e1310.diff ⟨1, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_1) (congrArg (Expr.smartMul e1309) derivative_182_1)).trans (by with_unfolding_all rfl)

theorem derivative_1309_2 : e1309.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_2) (congrArg (Expr.smartMul e66) derivative_125_2)).trans (by with_unfolding_all rfl)

theorem derivative_1310_2 : e1310.diff ⟨2, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_2) (congrArg (Expr.smartMul e1309) derivative_182_2)).trans (by with_unfolding_all rfl)

theorem derivative_1309_3 : e1309.diff ⟨3, by decide⟩ = e15348 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_3) (congrArg (Expr.smartMul e66) derivative_125_3)).trans (by with_unfolding_all rfl)

theorem derivative_1310_3 : e1310.diff ⟨3, by decide⟩ = e15351 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_3) (congrArg (Expr.smartMul e1309) derivative_182_3)).trans (by with_unfolding_all rfl)

theorem derivative_1309_4 : e1309.diff ⟨4, by decide⟩ = e15352 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_4) (congrArg (Expr.smartMul e66) derivative_125_4)).trans (by with_unfolding_all rfl)

theorem derivative_1310_4 : e1310.diff ⟨4, by decide⟩ = e15355 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_4) (congrArg (Expr.smartMul e1309) derivative_182_4)).trans (by with_unfolding_all rfl)

theorem derivative_1309_5 : e1309.diff ⟨5, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_5) (congrArg (Expr.smartMul e66) derivative_125_5)).trans (by with_unfolding_all rfl)

theorem derivative_1310_5 : e1310.diff ⟨5, by decide⟩ = e15356 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_5) (congrArg (Expr.smartMul e1309) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_1309_6 : e1309.diff ⟨6, by decide⟩ = e15358 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_6) (congrArg (Expr.smartMul e66) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_1310_6 : e1310.diff ⟨6, by decide⟩ = e15361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_6) (congrArg (Expr.smartMul e1309) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_1309_7 : e1309.diff ⟨7, by decide⟩ = e15362 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_7) (congrArg (Expr.smartMul e66) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_1310_7 : e1310.diff ⟨7, by decide⟩ = e15365 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_7) (congrArg (Expr.smartMul e1309) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_1309_8 : e1309.diff ⟨8, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_8) (congrArg (Expr.smartMul e66) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_1310_8 : e1310.diff ⟨8, by decide⟩ = e15366 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_8) (congrArg (Expr.smartMul e1309) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_1309_9 : e1309.diff ⟨9, by decide⟩ = e15368 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_9) (congrArg (Expr.smartMul e66) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_1310_9 : e1310.diff ⟨9, by decide⟩ = e15371 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_9) (congrArg (Expr.smartMul e1309) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_1309_10 : e1309.diff ⟨10, by decide⟩ = e15372 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_10) (congrArg (Expr.smartMul e66) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_1310_10 : e1310.diff ⟨10, by decide⟩ = e15375 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_10) (congrArg (Expr.smartMul e1309) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_1309_11 : e1309.diff ⟨11, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_11) (congrArg (Expr.smartMul e66) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_1310_11 : e1310.diff ⟨11, by decide⟩ = e15376 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_11) (congrArg (Expr.smartMul e1309) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_1309_12 : e1309.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_12) (congrArg (Expr.smartMul e66) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_1310_12 : e1310.diff ⟨12, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_12) (congrArg (Expr.smartMul e1309) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_1309_13 : e1309.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_13) (congrArg (Expr.smartMul e66) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_1310_13 : e1310.diff ⟨13, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_13) (congrArg (Expr.smartMul e1309) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_1309_14 : e1309.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_14) (congrArg (Expr.smartMul e66) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_1310_14 : e1310.diff ⟨14, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_14) (congrArg (Expr.smartMul e1309) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_1309_15 : e1309.diff ⟨15, by decide⟩ = e15378 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_15) (congrArg (Expr.smartMul e66) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_1310_15 : e1310.diff ⟨15, by decide⟩ = e15381 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_15) (congrArg (Expr.smartMul e1309) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_1309_16 : e1309.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_16) (congrArg (Expr.smartMul e66) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_1310_16 : e1310.diff ⟨16, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_16) (congrArg (Expr.smartMul e1309) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_1309_17 : e1309.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_66_17) (congrArg (Expr.smartMul e66) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_1310_17 : e1310.diff ⟨17, by decide⟩ = e16 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_1309_17) (congrArg (Expr.smartMul e1309) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem model_identity : e190 = Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩) b190 := by
  rw [← model_identity]; exact h190

theorem gradient_identity_0 : e190.diff ⟨0, by decide⟩ = e16 := derivative_190_0

theorem hessian_identity_0_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_0_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_0_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_0_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_0_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_0_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_0_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_0_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_0_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_0_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_0_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_0_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_0_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_0_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_0_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_0_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_0_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_0_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_1 : e190.diff ⟨1, by decide⟩ = e16 := derivative_190_1

theorem hessian_identity_1_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_1_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_1_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_1_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_1_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_1_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_1_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_1_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_1_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_1_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_1_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_1_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_1_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_1_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_1_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_1_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_1_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_1_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_2 : e190.diff ⟨2, by decide⟩ = e16 := derivative_190_2

theorem hessian_identity_2_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_2_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_2_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_2_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_2_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_2_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_2_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_2_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_2_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_2_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_2_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_2_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_2_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_2_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_2_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_2_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_2_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_2_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_3 : e190.diff ⟨3, by decide⟩ = e415 := derivative_190_3

theorem hessian_identity_3_0 : e415.diff ⟨0, by decide⟩ = e16 := derivative_415_0

theorem hessian_identity_3_1 : e415.diff ⟨1, by decide⟩ = e16 := derivative_415_1

theorem hessian_identity_3_2 : e415.diff ⟨2, by decide⟩ = e16 := derivative_415_2

theorem hessian_identity_3_3 : e415.diff ⟨3, by decide⟩ = e1713 := derivative_415_3

theorem hessian_identity_3_4 : e415.diff ⟨4, by decide⟩ = e1912 := derivative_415_4

theorem hessian_identity_3_5 : e415.diff ⟨5, by decide⟩ = e1987 := derivative_415_5

theorem hessian_identity_3_6 : e415.diff ⟨6, by decide⟩ = e2333 := derivative_415_6

theorem hessian_identity_3_7 : e415.diff ⟨7, by decide⟩ = e2532 := derivative_415_7

theorem hessian_identity_3_8 : e415.diff ⟨8, by decide⟩ = e2607 := derivative_415_8

theorem hessian_identity_3_9 : e415.diff ⟨9, by decide⟩ = e2925 := derivative_415_9

theorem hessian_identity_3_10 : e415.diff ⟨10, by decide⟩ = e3132 := derivative_415_10

theorem hessian_identity_3_11 : e415.diff ⟨11, by decide⟩ = e3215 := derivative_415_11

theorem hessian_identity_3_12 : e415.diff ⟨12, by decide⟩ = e413 := derivative_415_12

theorem hessian_identity_3_13 : e415.diff ⟨13, by decide⟩ = e3222 := derivative_415_13

theorem hessian_identity_3_14 : e415.diff ⟨14, by decide⟩ = e16 := derivative_415_14

theorem hessian_identity_3_15 : e415.diff ⟨15, by decide⟩ = e3545 := derivative_415_15

theorem hessian_identity_3_16 : e415.diff ⟨16, by decide⟩ = e16 := derivative_415_16

theorem hessian_identity_3_17 : e415.diff ⟨17, by decide⟩ = e3551 := derivative_415_17

theorem gradient_identity_4 : e190.diff ⟨4, by decide⟩ = e516 := derivative_190_4

theorem hessian_identity_4_0 : e516.diff ⟨0, by decide⟩ = e16 := derivative_516_0

theorem hessian_identity_4_1 : e516.diff ⟨1, by decide⟩ = e16 := derivative_516_1

theorem hessian_identity_4_2 : e516.diff ⟨2, by decide⟩ = e16 := derivative_516_2

theorem hessian_identity_4_3 : e516.diff ⟨3, by decide⟩ = e3722 := derivative_516_3

theorem hessian_identity_4_4 : e516.diff ⟨4, by decide⟩ = e3914 := derivative_516_4

theorem hessian_identity_4_5 : e516.diff ⟨5, by decide⟩ = e3979 := derivative_516_5

theorem hessian_identity_4_6 : e516.diff ⟨6, by decide⟩ = e4146 := derivative_516_6

theorem hessian_identity_4_7 : e516.diff ⟨7, by decide⟩ = e4336 := derivative_516_7

theorem hessian_identity_4_8 : e516.diff ⟨8, by decide⟩ = e4401 := derivative_516_8

theorem hessian_identity_4_9 : e516.diff ⟨9, by decide⟩ = e4568 := derivative_516_9

theorem hessian_identity_4_10 : e516.diff ⟨10, by decide⟩ = e4730 := derivative_516_10

theorem hessian_identity_4_11 : e516.diff ⟨11, by decide⟩ = e4797 := derivative_516_11

theorem hessian_identity_4_12 : e516.diff ⟨12, by decide⟩ = e514 := derivative_516_12

theorem hessian_identity_4_13 : e516.diff ⟨13, by decide⟩ = e4802 := derivative_516_13

theorem hessian_identity_4_14 : e516.diff ⟨14, by decide⟩ = e16 := derivative_516_14

theorem hessian_identity_4_15 : e516.diff ⟨15, by decide⟩ = e4969 := derivative_516_15

theorem hessian_identity_4_16 : e516.diff ⟨16, by decide⟩ = e16 := derivative_516_16

theorem hessian_identity_4_17 : e516.diff ⟨17, by decide⟩ = e4973 := derivative_516_17

theorem gradient_identity_5 : e190.diff ⟨5, by decide⟩ = e563 := derivative_190_5

theorem hessian_identity_5_0 : e563.diff ⟨0, by decide⟩ = e16 := derivative_563_0

theorem hessian_identity_5_1 : e563.diff ⟨1, by decide⟩ = e16 := derivative_563_1

theorem hessian_identity_5_2 : e563.diff ⟨2, by decide⟩ = e16 := derivative_563_2

theorem hessian_identity_5_3 : e563.diff ⟨3, by decide⟩ = e5042 := derivative_563_3

theorem hessian_identity_5_4 : e563.diff ⟨4, by decide⟩ = e5107 := derivative_563_4

theorem hessian_identity_5_5 : e563.diff ⟨5, by decide⟩ = e5197 := derivative_563_5

theorem hessian_identity_5_6 : e563.diff ⟨6, by decide⟩ = e5262 := derivative_563_6

theorem hessian_identity_5_7 : e563.diff ⟨7, by decide⟩ = e5327 := derivative_563_7

theorem hessian_identity_5_8 : e563.diff ⟨8, by decide⟩ = e5415 := derivative_563_8

theorem hessian_identity_5_9 : e563.diff ⟨9, by decide⟩ = e5480 := derivative_563_9

theorem hessian_identity_5_10 : e563.diff ⟨10, by decide⟩ = e5545 := derivative_563_10

theorem hessian_identity_5_11 : e563.diff ⟨11, by decide⟩ = e5605 := derivative_563_11

theorem hessian_identity_5_12 : e563.diff ⟨12, by decide⟩ = e561 := derivative_563_12

theorem hessian_identity_5_13 : e563.diff ⟨13, by decide⟩ = e5606 := derivative_563_13

theorem hessian_identity_5_14 : e563.diff ⟨14, by decide⟩ = e16 := derivative_563_14

theorem hessian_identity_5_15 : e563.diff ⟨15, by decide⟩ = e5671 := derivative_563_15

theorem hessian_identity_5_16 : e563.diff ⟨16, by decide⟩ = e16 := derivative_563_16

theorem hessian_identity_5_17 : e563.diff ⟨17, by decide⟩ = e5672 := derivative_563_17

theorem gradient_identity_6 : e190.diff ⟨6, by decide⟩ = e718 := derivative_190_6

theorem hessian_identity_6_0 : e718.diff ⟨0, by decide⟩ = e16 := derivative_718_0

theorem hessian_identity_6_1 : e718.diff ⟨1, by decide⟩ = e16 := derivative_718_1

theorem hessian_identity_6_2 : e718.diff ⟨2, by decide⟩ = e16 := derivative_718_2

theorem hessian_identity_6_3 : e718.diff ⟨3, by decide⟩ = e5963 := derivative_718_3

theorem hessian_identity_6_4 : e718.diff ⟨4, by decide⟩ = e6130 := derivative_718_4

theorem hessian_identity_6_5 : e718.diff ⟨5, by decide⟩ = e6195 := derivative_718_5

theorem hessian_identity_6_6 : e718.diff ⟨6, by decide⟩ = e6487 := derivative_718_6

theorem hessian_identity_6_7 : e718.diff ⟨7, by decide⟩ = e6654 := derivative_718_7

theorem hessian_identity_6_8 : e718.diff ⟨8, by decide⟩ = e6719 := derivative_718_8

theorem hessian_identity_6_9 : e718.diff ⟨9, by decide⟩ = e6983 := derivative_718_9

theorem hessian_identity_6_10 : e718.diff ⟨10, by decide⟩ = e7152 := derivative_718_10

theorem hessian_identity_6_11 : e718.diff ⟨11, by decide⟩ = e7219 := derivative_718_11

theorem hessian_identity_6_12 : e718.diff ⟨12, by decide⟩ = e716 := derivative_718_12

theorem hessian_identity_6_13 : e718.diff ⟨13, by decide⟩ = e7226 := derivative_718_13

theorem hessian_identity_6_14 : e718.diff ⟨14, by decide⟩ = e16 := derivative_718_14

theorem hessian_identity_6_15 : e718.diff ⟨15, by decide⟩ = e7495 := derivative_718_15

theorem hessian_identity_6_16 : e718.diff ⟨16, by decide⟩ = e16 := derivative_718_16

theorem hessian_identity_6_17 : e718.diff ⟨17, by decide⟩ = e7501 := derivative_718_17

theorem gradient_identity_7 : e190.diff ⟨7, by decide⟩ = e819 := derivative_190_7

theorem hessian_identity_7_0 : e819.diff ⟨0, by decide⟩ = e16 := derivative_819_0

theorem hessian_identity_7_1 : e819.diff ⟨1, by decide⟩ = e16 := derivative_819_1

theorem hessian_identity_7_2 : e819.diff ⟨2, by decide⟩ = e16 := derivative_819_2

theorem hessian_identity_7_3 : e819.diff ⟨3, by decide⟩ = e7669 := derivative_819_3

theorem hessian_identity_7_4 : e819.diff ⟨4, by decide⟩ = e7857 := derivative_819_4

theorem hessian_identity_7_5 : e819.diff ⟨5, by decide⟩ = e7922 := derivative_819_5

theorem hessian_identity_7_6 : e819.diff ⟨6, by decide⟩ = e8089 := derivative_819_6

theorem hessian_identity_7_7 : e819.diff ⟨7, by decide⟩ = e8279 := derivative_819_7

theorem hessian_identity_7_8 : e819.diff ⟨8, by decide⟩ = e8344 := derivative_819_8

theorem hessian_identity_7_9 : e819.diff ⟨9, by decide⟩ = e8511 := derivative_819_9

theorem hessian_identity_7_10 : e819.diff ⟨10, by decide⟩ = e8673 := derivative_819_10

theorem hessian_identity_7_11 : e819.diff ⟨11, by decide⟩ = e8740 := derivative_819_11

theorem hessian_identity_7_12 : e819.diff ⟨12, by decide⟩ = e817 := derivative_819_12

theorem hessian_identity_7_13 : e819.diff ⟨13, by decide⟩ = e8745 := derivative_819_13

theorem hessian_identity_7_14 : e819.diff ⟨14, by decide⟩ = e16 := derivative_819_14

theorem hessian_identity_7_15 : e819.diff ⟨15, by decide⟩ = e8912 := derivative_819_15

theorem hessian_identity_7_16 : e819.diff ⟨16, by decide⟩ = e16 := derivative_819_16

theorem hessian_identity_7_17 : e819.diff ⟨17, by decide⟩ = e8916 := derivative_819_17

theorem gradient_identity_8 : e190.diff ⟨8, by decide⟩ = e866 := derivative_190_8

theorem hessian_identity_8_0 : e866.diff ⟨0, by decide⟩ = e16 := derivative_866_0

theorem hessian_identity_8_1 : e866.diff ⟨1, by decide⟩ = e16 := derivative_866_1

theorem hessian_identity_8_2 : e866.diff ⟨2, by decide⟩ = e16 := derivative_866_2

theorem hessian_identity_8_3 : e866.diff ⟨3, by decide⟩ = e8982 := derivative_866_3

theorem hessian_identity_8_4 : e866.diff ⟨4, by decide⟩ = e9047 := derivative_866_4

theorem hessian_identity_8_5 : e866.diff ⟨5, by decide⟩ = e9133 := derivative_866_5

theorem hessian_identity_8_6 : e866.diff ⟨6, by decide⟩ = e9198 := derivative_866_6

theorem hessian_identity_8_7 : e866.diff ⟨7, by decide⟩ = e9263 := derivative_866_7

theorem hessian_identity_8_8 : e866.diff ⟨8, by decide⟩ = e9351 := derivative_866_8

theorem hessian_identity_8_9 : e866.diff ⟨9, by decide⟩ = e9416 := derivative_866_9

theorem hessian_identity_8_10 : e866.diff ⟨10, by decide⟩ = e9481 := derivative_866_10

theorem hessian_identity_8_11 : e866.diff ⟨11, by decide⟩ = e9541 := derivative_866_11

theorem hessian_identity_8_12 : e866.diff ⟨12, by decide⟩ = e864 := derivative_866_12

theorem hessian_identity_8_13 : e866.diff ⟨13, by decide⟩ = e9542 := derivative_866_13

theorem hessian_identity_8_14 : e866.diff ⟨14, by decide⟩ = e16 := derivative_866_14

theorem hessian_identity_8_15 : e866.diff ⟨15, by decide⟩ = e9607 := derivative_866_15

theorem hessian_identity_8_16 : e866.diff ⟨16, by decide⟩ = e16 := derivative_866_16

theorem hessian_identity_8_17 : e866.diff ⟨17, by decide⟩ = e9608 := derivative_866_17

theorem gradient_identity_9 : e190.diff ⟨9, by decide⟩ = e1010 := derivative_190_9

theorem hessian_identity_9_0 : e1010.diff ⟨0, by decide⟩ = e16 := derivative_1010_0

theorem hessian_identity_9_1 : e1010.diff ⟨1, by decide⟩ = e16 := derivative_1010_1

theorem hessian_identity_9_2 : e1010.diff ⟨2, by decide⟩ = e16 := derivative_1010_2

theorem hessian_identity_9_3 : e1010.diff ⟨3, by decide⟩ = e9878 := derivative_1010_3

theorem hessian_identity_9_4 : e1010.diff ⟨4, by decide⟩ = e10045 := derivative_1010_4

theorem hessian_identity_9_5 : e1010.diff ⟨5, by decide⟩ = e10110 := derivative_1010_5

theorem hessian_identity_9_6 : e1010.diff ⟨6, by decide⟩ = e10374 := derivative_1010_6

theorem hessian_identity_9_7 : e1010.diff ⟨7, by decide⟩ = e10541 := derivative_1010_7

theorem hessian_identity_9_8 : e1010.diff ⟨8, by decide⟩ = e10606 := derivative_1010_8

theorem hessian_identity_9_9 : e1010.diff ⟨9, by decide⟩ = e10884 := derivative_1010_9

theorem hessian_identity_9_10 : e1010.diff ⟨10, by decide⟩ = e11053 := derivative_1010_10

theorem hessian_identity_9_11 : e1010.diff ⟨11, by decide⟩ = e11120 := derivative_1010_11

theorem hessian_identity_9_12 : e1010.diff ⟨12, by decide⟩ = e1008 := derivative_1010_12

theorem hessian_identity_9_13 : e1010.diff ⟨13, by decide⟩ = e11127 := derivative_1010_13

theorem hessian_identity_9_14 : e1010.diff ⟨14, by decide⟩ = e16 := derivative_1010_14

theorem hessian_identity_9_15 : e1010.diff ⟨15, by decide⟩ = e11404 := derivative_1010_15

theorem hessian_identity_9_16 : e1010.diff ⟨16, by decide⟩ = e16 := derivative_1010_16

theorem hessian_identity_9_17 : e1010.diff ⟨17, by decide⟩ = e11410 := derivative_1010_17

theorem gradient_identity_10 : e190.diff ⟨10, by decide⟩ = e1100 := derivative_190_10

theorem hessian_identity_10_0 : e1100.diff ⟨0, by decide⟩ = e16 := derivative_1100_0

theorem hessian_identity_10_1 : e1100.diff ⟨1, by decide⟩ = e16 := derivative_1100_1

theorem hessian_identity_10_2 : e1100.diff ⟨2, by decide⟩ = e16 := derivative_1100_2

theorem hessian_identity_10_3 : e1100.diff ⟨3, by decide⟩ = e11579 := derivative_1100_3

theorem hessian_identity_10_4 : e1100.diff ⟨4, by decide⟩ = e11741 := derivative_1100_4

theorem hessian_identity_10_5 : e1100.diff ⟨5, by decide⟩ = e11806 := derivative_1100_5

theorem hessian_identity_10_6 : e1100.diff ⟨6, by decide⟩ = e11975 := derivative_1100_6

theorem hessian_identity_10_7 : e1100.diff ⟨7, by decide⟩ = e12137 := derivative_1100_7

theorem hessian_identity_10_8 : e1100.diff ⟨8, by decide⟩ = e12202 := derivative_1100_8

theorem hessian_identity_10_9 : e1100.diff ⟨9, by decide⟩ = e12371 := derivative_1100_9

theorem hessian_identity_10_10 : e1100.diff ⟨10, by decide⟩ = e12540 := derivative_1100_10

theorem hessian_identity_10_11 : e1100.diff ⟨11, by decide⟩ = e12607 := derivative_1100_11

theorem hessian_identity_10_12 : e1100.diff ⟨12, by decide⟩ = e1098 := derivative_1100_12

theorem hessian_identity_10_13 : e1100.diff ⟨13, by decide⟩ = e12612 := derivative_1100_13

theorem hessian_identity_10_14 : e1100.diff ⟨14, by decide⟩ = e16 := derivative_1100_14

theorem hessian_identity_10_15 : e1100.diff ⟨15, by decide⟩ = e12781 := derivative_1100_15

theorem hessian_identity_10_16 : e1100.diff ⟨16, by decide⟩ = e16 := derivative_1100_16

theorem hessian_identity_10_17 : e1100.diff ⟨17, by decide⟩ = e12785 := derivative_1100_17

theorem gradient_identity_11 : e190.diff ⟨11, by decide⟩ = e1136 := derivative_190_11

theorem hessian_identity_11_0 : e1136.diff ⟨0, by decide⟩ = e16 := derivative_1136_0

theorem hessian_identity_11_1 : e1136.diff ⟨1, by decide⟩ = e16 := derivative_1136_1

theorem hessian_identity_11_2 : e1136.diff ⟨2, by decide⟩ = e16 := derivative_1136_2

theorem hessian_identity_11_3 : e1136.diff ⟨3, by decide⟩ = e12852 := derivative_1136_3

theorem hessian_identity_11_4 : e1136.diff ⟨4, by decide⟩ = e12919 := derivative_1136_4

theorem hessian_identity_11_5 : e1136.diff ⟨5, by decide⟩ = e12979 := derivative_1136_5

theorem hessian_identity_11_6 : e1136.diff ⟨6, by decide⟩ = e13046 := derivative_1136_6

theorem hessian_identity_11_7 : e1136.diff ⟨7, by decide⟩ = e13113 := derivative_1136_7

theorem hessian_identity_11_8 : e1136.diff ⟨8, by decide⟩ = e13173 := derivative_1136_8

theorem hessian_identity_11_9 : e1136.diff ⟨9, by decide⟩ = e13240 := derivative_1136_9

theorem hessian_identity_11_10 : e1136.diff ⟨10, by decide⟩ = e13307 := derivative_1136_10

theorem hessian_identity_11_11 : e1136.diff ⟨11, by decide⟩ = e13374 := derivative_1136_11

theorem hessian_identity_11_12 : e1136.diff ⟨12, by decide⟩ = e1134 := derivative_1136_12

theorem hessian_identity_11_13 : e1136.diff ⟨13, by decide⟩ = e13375 := derivative_1136_13

theorem hessian_identity_11_14 : e1136.diff ⟨14, by decide⟩ = e16 := derivative_1136_14

theorem hessian_identity_11_15 : e1136.diff ⟨15, by decide⟩ = e13442 := derivative_1136_15

theorem hessian_identity_11_16 : e1136.diff ⟨16, by decide⟩ = e16 := derivative_1136_16

theorem hessian_identity_11_17 : e1136.diff ⟨17, by decide⟩ = e13443 := derivative_1136_17

theorem gradient_identity_12 : e190.diff ⟨12, by decide⟩ = e178 := derivative_190_12

theorem hessian_identity_12_0 : e178.diff ⟨0, by decide⟩ = e16 := derivative_178_0

theorem hessian_identity_12_1 : e178.diff ⟨1, by decide⟩ = e16 := derivative_178_1

theorem hessian_identity_12_2 : e178.diff ⟨2, by decide⟩ = e16 := derivative_178_2

theorem hessian_identity_12_3 : e178.diff ⟨3, by decide⟩ = e413 := derivative_178_3

theorem hessian_identity_12_4 : e178.diff ⟨4, by decide⟩ = e514 := derivative_178_4

theorem hessian_identity_12_5 : e178.diff ⟨5, by decide⟩ = e561 := derivative_178_5

theorem hessian_identity_12_6 : e178.diff ⟨6, by decide⟩ = e716 := derivative_178_6

theorem hessian_identity_12_7 : e178.diff ⟨7, by decide⟩ = e817 := derivative_178_7

theorem hessian_identity_12_8 : e178.diff ⟨8, by decide⟩ = e864 := derivative_178_8

theorem hessian_identity_12_9 : e178.diff ⟨9, by decide⟩ = e1008 := derivative_178_9

theorem hessian_identity_12_10 : e178.diff ⟨10, by decide⟩ = e1098 := derivative_178_10

theorem hessian_identity_12_11 : e178.diff ⟨11, by decide⟩ = e1134 := derivative_178_11

theorem hessian_identity_12_12 : e178.diff ⟨12, by decide⟩ = e16 := derivative_178_12

theorem hessian_identity_12_13 : e178.diff ⟨13, by decide⟩ = e16 := derivative_178_13

theorem hessian_identity_12_14 : e178.diff ⟨14, by decide⟩ = e16 := derivative_178_14

theorem hessian_identity_12_15 : e178.diff ⟨15, by decide⟩ = e1306 := derivative_178_15

theorem hessian_identity_12_16 : e178.diff ⟨16, by decide⟩ = e16 := derivative_178_16

theorem hessian_identity_12_17 : e178.diff ⟨17, by decide⟩ = e16 := derivative_178_17

theorem gradient_identity_13 : e190.diff ⟨13, by decide⟩ = e1139 := derivative_190_13

theorem hessian_identity_13_0 : e1139.diff ⟨0, by decide⟩ = e16 := derivative_1139_0

theorem hessian_identity_13_1 : e1139.diff ⟨1, by decide⟩ = e16 := derivative_1139_1

theorem hessian_identity_13_2 : e1139.diff ⟨2, by decide⟩ = e16 := derivative_1139_2

theorem hessian_identity_13_3 : e1139.diff ⟨3, by decide⟩ = e13449 := derivative_1139_3

theorem hessian_identity_13_4 : e1139.diff ⟨4, by decide⟩ = e13454 := derivative_1139_4

theorem hessian_identity_13_5 : e1139.diff ⟨5, by decide⟩ = e13455 := derivative_1139_5

theorem hessian_identity_13_6 : e1139.diff ⟨6, by decide⟩ = e13461 := derivative_1139_6

theorem hessian_identity_13_7 : e1139.diff ⟨7, by decide⟩ = e13466 := derivative_1139_7

theorem hessian_identity_13_8 : e1139.diff ⟨8, by decide⟩ = e13467 := derivative_1139_8

theorem hessian_identity_13_9 : e1139.diff ⟨9, by decide⟩ = e13473 := derivative_1139_9

theorem hessian_identity_13_10 : e1139.diff ⟨10, by decide⟩ = e13478 := derivative_1139_10

theorem hessian_identity_13_11 : e1139.diff ⟨11, by decide⟩ = e13479 := derivative_1139_11

theorem hessian_identity_13_12 : e1139.diff ⟨12, by decide⟩ = e16 := derivative_1139_12

theorem hessian_identity_13_13 : e1139.diff ⟨13, by decide⟩ = e16 := derivative_1139_13

theorem hessian_identity_13_14 : e1139.diff ⟨14, by decide⟩ = e16 := derivative_1139_14

theorem hessian_identity_13_15 : e1139.diff ⟨15, by decide⟩ = e13486 := derivative_1139_15

theorem hessian_identity_13_16 : e1139.diff ⟨16, by decide⟩ = e16 := derivative_1139_16

theorem hessian_identity_13_17 : e1139.diff ⟨17, by decide⟩ = e16 := derivative_1139_17

theorem gradient_identity_14 : e190.diff ⟨14, by decide⟩ = e16 := derivative_190_14

theorem hessian_identity_14_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_14_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_14_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_14_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_14_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_14_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_14_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_14_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_14_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_14_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_14_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_14_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_14_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_14_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_14_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_14_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_14_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_14_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_15 : e190.diff ⟨15, by decide⟩ = e1308 := derivative_190_15

theorem hessian_identity_15_0 : e1308.diff ⟨0, by decide⟩ = e16 := derivative_1308_0

theorem hessian_identity_15_1 : e1308.diff ⟨1, by decide⟩ = e16 := derivative_1308_1

theorem hessian_identity_15_2 : e1308.diff ⟨2, by decide⟩ = e16 := derivative_1308_2

theorem hessian_identity_15_3 : e1308.diff ⟨3, by decide⟩ = e13764 := derivative_1308_3

theorem hessian_identity_15_4 : e1308.diff ⟨4, by decide⟩ = e13931 := derivative_1308_4

theorem hessian_identity_15_5 : e1308.diff ⟨5, by decide⟩ = e13996 := derivative_1308_5

theorem hessian_identity_15_6 : e1308.diff ⟨6, by decide⟩ = e14265 := derivative_1308_6

theorem hessian_identity_15_7 : e1308.diff ⟨7, by decide⟩ = e14432 := derivative_1308_7

theorem hessian_identity_15_8 : e1308.diff ⟨8, by decide⟩ = e14497 := derivative_1308_8

theorem hessian_identity_15_9 : e1308.diff ⟨9, by decide⟩ = e14768 := derivative_1308_9

theorem hessian_identity_15_10 : e1308.diff ⟨10, by decide⟩ = e14937 := derivative_1308_10

theorem hessian_identity_15_11 : e1308.diff ⟨11, by decide⟩ = e15004 := derivative_1308_11

theorem hessian_identity_15_12 : e1308.diff ⟨12, by decide⟩ = e1306 := derivative_1308_12

theorem hessian_identity_15_13 : e1308.diff ⟨13, by decide⟩ = e15010 := derivative_1308_13

theorem hessian_identity_15_14 : e1308.diff ⟨14, by decide⟩ = e16 := derivative_1308_14

theorem hessian_identity_15_15 : e1308.diff ⟨15, by decide⟩ = e15340 := derivative_1308_15

theorem hessian_identity_15_16 : e1308.diff ⟨16, by decide⟩ = e16 := derivative_1308_16

theorem hessian_identity_15_17 : e1308.diff ⟨17, by decide⟩ = e15346 := derivative_1308_17

theorem gradient_identity_16 : e190.diff ⟨16, by decide⟩ = e16 := derivative_190_16

theorem hessian_identity_16_0 : e16.diff ⟨0, by decide⟩ = e16 := derivative_16_0

theorem hessian_identity_16_1 : e16.diff ⟨1, by decide⟩ = e16 := derivative_16_1

theorem hessian_identity_16_2 : e16.diff ⟨2, by decide⟩ = e16 := derivative_16_2

theorem hessian_identity_16_3 : e16.diff ⟨3, by decide⟩ = e16 := derivative_16_3

theorem hessian_identity_16_4 : e16.diff ⟨4, by decide⟩ = e16 := derivative_16_4

theorem hessian_identity_16_5 : e16.diff ⟨5, by decide⟩ = e16 := derivative_16_5

theorem hessian_identity_16_6 : e16.diff ⟨6, by decide⟩ = e16 := derivative_16_6

theorem hessian_identity_16_7 : e16.diff ⟨7, by decide⟩ = e16 := derivative_16_7

theorem hessian_identity_16_8 : e16.diff ⟨8, by decide⟩ = e16 := derivative_16_8

theorem hessian_identity_16_9 : e16.diff ⟨9, by decide⟩ = e16 := derivative_16_9

theorem hessian_identity_16_10 : e16.diff ⟨10, by decide⟩ = e16 := derivative_16_10

theorem hessian_identity_16_11 : e16.diff ⟨11, by decide⟩ = e16 := derivative_16_11

theorem hessian_identity_16_12 : e16.diff ⟨12, by decide⟩ = e16 := derivative_16_12

theorem hessian_identity_16_13 : e16.diff ⟨13, by decide⟩ = e16 := derivative_16_13

theorem hessian_identity_16_14 : e16.diff ⟨14, by decide⟩ = e16 := derivative_16_14

theorem hessian_identity_16_15 : e16.diff ⟨15, by decide⟩ = e16 := derivative_16_15

theorem hessian_identity_16_16 : e16.diff ⟨16, by decide⟩ = e16 := derivative_16_16

theorem hessian_identity_16_17 : e16.diff ⟨17, by decide⟩ = e16 := derivative_16_17

theorem gradient_identity_17 : e190.diff ⟨17, by decide⟩ = e1310 := derivative_190_17

theorem hessian_identity_17_0 : e1310.diff ⟨0, by decide⟩ = e16 := derivative_1310_0

theorem hessian_identity_17_1 : e1310.diff ⟨1, by decide⟩ = e16 := derivative_1310_1

theorem hessian_identity_17_2 : e1310.diff ⟨2, by decide⟩ = e16 := derivative_1310_2

theorem hessian_identity_17_3 : e1310.diff ⟨3, by decide⟩ = e15351 := derivative_1310_3

theorem hessian_identity_17_4 : e1310.diff ⟨4, by decide⟩ = e15355 := derivative_1310_4

theorem hessian_identity_17_5 : e1310.diff ⟨5, by decide⟩ = e15356 := derivative_1310_5

theorem hessian_identity_17_6 : e1310.diff ⟨6, by decide⟩ = e15361 := derivative_1310_6

theorem hessian_identity_17_7 : e1310.diff ⟨7, by decide⟩ = e15365 := derivative_1310_7

theorem hessian_identity_17_8 : e1310.diff ⟨8, by decide⟩ = e15366 := derivative_1310_8

theorem hessian_identity_17_9 : e1310.diff ⟨9, by decide⟩ = e15371 := derivative_1310_9

theorem hessian_identity_17_10 : e1310.diff ⟨10, by decide⟩ = e15375 := derivative_1310_10

theorem hessian_identity_17_11 : e1310.diff ⟨11, by decide⟩ = e15376 := derivative_1310_11

theorem hessian_identity_17_12 : e1310.diff ⟨12, by decide⟩ = e16 := derivative_1310_12

theorem hessian_identity_17_13 : e1310.diff ⟨13, by decide⟩ = e16 := derivative_1310_13

theorem hessian_identity_17_14 : e1310.diff ⟨14, by decide⟩ = e16 := derivative_1310_14

theorem hessian_identity_17_15 : e1310.diff ⟨15, by decide⟩ = e15381 := derivative_1310_15

theorem hessian_identity_17_16 : e1310.diff ⟨16, by decide⟩ = e16 := derivative_1310_16

theorem hessian_identity_17_17 : e1310.diff ⟨17, by decide⟩ = e16 := derivative_1310_17

def gradientBalls : Fin 18 → Ball := ![b16, b16, b16, b415, b516, b563, b718, b819, b866, b1010, b1100, b1136, b178, b1139, b16, b1308, b16, b1310]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h16
  · rw [gradient_identity_1]; exact h16
  · rw [gradient_identity_2]; exact h16
  · rw [gradient_identity_3]; exact h415
  · rw [gradient_identity_4]; exact h516
  · rw [gradient_identity_5]; exact h563
  · rw [gradient_identity_6]; exact h718
  · rw [gradient_identity_7]; exact h819
  · rw [gradient_identity_8]; exact h866
  · rw [gradient_identity_9]; exact h1010
  · rw [gradient_identity_10]; exact h1100
  · rw [gradient_identity_11]; exact h1136
  · rw [gradient_identity_12]; exact h178
  · rw [gradient_identity_13]; exact h1139
  · rw [gradient_identity_14]; exact h16
  · rw [gradient_identity_15]; exact h1308
  · rw [gradient_identity_16]; exact h16
  · rw [gradient_identity_17]; exact h1310

def hessianBalls : Fin 18 → Fin 18 → Ball := ![![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b1713, b1912, b1987, b2333, b2532, b2607, b2925, b3132, b3215, b413, b3222, b16, b3545, b16, b3551],
  ![b16, b16, b16, b3722, b3914, b3979, b4146, b4336, b4401, b4568, b4730, b4797, b514, b4802, b16, b4969, b16, b4973],
  ![b16, b16, b16, b5042, b5107, b5197, b5262, b5327, b5415, b5480, b5545, b5605, b561, b5606, b16, b5671, b16, b5672],
  ![b16, b16, b16, b5963, b6130, b6195, b6487, b6654, b6719, b6983, b7152, b7219, b716, b7226, b16, b7495, b16, b7501],
  ![b16, b16, b16, b7669, b7857, b7922, b8089, b8279, b8344, b8511, b8673, b8740, b817, b8745, b16, b8912, b16, b8916],
  ![b16, b16, b16, b8982, b9047, b9133, b9198, b9263, b9351, b9416, b9481, b9541, b864, b9542, b16, b9607, b16, b9608],
  ![b16, b16, b16, b9878, b10045, b10110, b10374, b10541, b10606, b10884, b11053, b11120, b1008, b11127, b16, b11404, b16, b11410],
  ![b16, b16, b16, b11579, b11741, b11806, b11975, b12137, b12202, b12371, b12540, b12607, b1098, b12612, b16, b12781, b16, b12785],
  ![b16, b16, b16, b12852, b12919, b12979, b13046, b13113, b13173, b13240, b13307, b13374, b1134, b13375, b16, b13442, b16, b13443],
  ![b16, b16, b16, b413, b514, b561, b716, b817, b864, b1008, b1098, b1134, b16, b16, b16, b1306, b16, b16],
  ![b16, b16, b16, b13449, b13454, b13455, b13461, b13466, b13467, b13473, b13478, b13479, b16, b16, b16, b13486, b16, b16],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b13764, b13931, b13996, b14265, b14432, b14497, b14768, b14937, b15004, b1306, b15010, b16, b15340, b16, b15346],
  ![b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16, b16],
  ![b16, b16, b16, b15351, b15355, b15356, b15361, b15365, b15366, b15371, b15375, b15376, b16, b16, b16, b15381, b16, b16]]

theorem hessian_row_0 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨0, by decide⟩).diff k) (hessianBalls ⟨0, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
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
  · rw [gradient_identity_0, hessian_identity_0_14]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_15]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_16]; exact h16
  · rw [gradient_identity_0, hessian_identity_0_17]; exact h16

theorem hessian_row_1 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨1, by decide⟩).diff k) (hessianBalls ⟨1, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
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
  · rw [gradient_identity_1, hessian_identity_1_14]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_15]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_16]; exact h16
  · rw [gradient_identity_1, hessian_identity_1_17]; exact h16

theorem hessian_row_2 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨2, by decide⟩).diff k) (hessianBalls ⟨2, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_2, hessian_identity_2_0]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_1]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_2]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_3]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_4]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_5]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_6]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_7]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_8]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_9]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_10]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_11]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_12]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_13]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_14]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_15]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_16]; exact h16
  · rw [gradient_identity_2, hessian_identity_2_17]; exact h16

theorem hessian_row_3 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨3, by decide⟩).diff k) (hessianBalls ⟨3, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_3, hessian_identity_3_0]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_1]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_2]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_3]; exact h1713
  · rw [gradient_identity_3, hessian_identity_3_4]; exact h1912
  · rw [gradient_identity_3, hessian_identity_3_5]; exact h1987
  · rw [gradient_identity_3, hessian_identity_3_6]; exact h2333
  · rw [gradient_identity_3, hessian_identity_3_7]; exact h2532
  · rw [gradient_identity_3, hessian_identity_3_8]; exact h2607
  · rw [gradient_identity_3, hessian_identity_3_9]; exact h2925
  · rw [gradient_identity_3, hessian_identity_3_10]; exact h3132
  · rw [gradient_identity_3, hessian_identity_3_11]; exact h3215
  · rw [gradient_identity_3, hessian_identity_3_12]; exact h413
  · rw [gradient_identity_3, hessian_identity_3_13]; exact h3222
  · rw [gradient_identity_3, hessian_identity_3_14]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_15]; exact h3545
  · rw [gradient_identity_3, hessian_identity_3_16]; exact h16
  · rw [gradient_identity_3, hessian_identity_3_17]; exact h3551

theorem hessian_row_4 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨4, by decide⟩).diff k) (hessianBalls ⟨4, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_4, hessian_identity_4_0]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_1]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_2]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_3]; exact h3722
  · rw [gradient_identity_4, hessian_identity_4_4]; exact h3914
  · rw [gradient_identity_4, hessian_identity_4_5]; exact h3979
  · rw [gradient_identity_4, hessian_identity_4_6]; exact h4146
  · rw [gradient_identity_4, hessian_identity_4_7]; exact h4336
  · rw [gradient_identity_4, hessian_identity_4_8]; exact h4401
  · rw [gradient_identity_4, hessian_identity_4_9]; exact h4568
  · rw [gradient_identity_4, hessian_identity_4_10]; exact h4730
  · rw [gradient_identity_4, hessian_identity_4_11]; exact h4797
  · rw [gradient_identity_4, hessian_identity_4_12]; exact h514
  · rw [gradient_identity_4, hessian_identity_4_13]; exact h4802
  · rw [gradient_identity_4, hessian_identity_4_14]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_15]; exact h4969
  · rw [gradient_identity_4, hessian_identity_4_16]; exact h16
  · rw [gradient_identity_4, hessian_identity_4_17]; exact h4973

theorem hessian_row_5 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨5, by decide⟩).diff k) (hessianBalls ⟨5, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_5, hessian_identity_5_0]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_1]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_2]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_3]; exact h5042
  · rw [gradient_identity_5, hessian_identity_5_4]; exact h5107
  · rw [gradient_identity_5, hessian_identity_5_5]; exact h5197
  · rw [gradient_identity_5, hessian_identity_5_6]; exact h5262
  · rw [gradient_identity_5, hessian_identity_5_7]; exact h5327
  · rw [gradient_identity_5, hessian_identity_5_8]; exact h5415
  · rw [gradient_identity_5, hessian_identity_5_9]; exact h5480
  · rw [gradient_identity_5, hessian_identity_5_10]; exact h5545
  · rw [gradient_identity_5, hessian_identity_5_11]; exact h5605
  · rw [gradient_identity_5, hessian_identity_5_12]; exact h561
  · rw [gradient_identity_5, hessian_identity_5_13]; exact h5606
  · rw [gradient_identity_5, hessian_identity_5_14]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_15]; exact h5671
  · rw [gradient_identity_5, hessian_identity_5_16]; exact h16
  · rw [gradient_identity_5, hessian_identity_5_17]; exact h5672

theorem hessian_row_6 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨6, by decide⟩).diff k) (hessianBalls ⟨6, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_6, hessian_identity_6_0]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_1]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_2]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_3]; exact h5963
  · rw [gradient_identity_6, hessian_identity_6_4]; exact h6130
  · rw [gradient_identity_6, hessian_identity_6_5]; exact h6195
  · rw [gradient_identity_6, hessian_identity_6_6]; exact h6487
  · rw [gradient_identity_6, hessian_identity_6_7]; exact h6654
  · rw [gradient_identity_6, hessian_identity_6_8]; exact h6719
  · rw [gradient_identity_6, hessian_identity_6_9]; exact h6983
  · rw [gradient_identity_6, hessian_identity_6_10]; exact h7152
  · rw [gradient_identity_6, hessian_identity_6_11]; exact h7219
  · rw [gradient_identity_6, hessian_identity_6_12]; exact h716
  · rw [gradient_identity_6, hessian_identity_6_13]; exact h7226
  · rw [gradient_identity_6, hessian_identity_6_14]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_15]; exact h7495
  · rw [gradient_identity_6, hessian_identity_6_16]; exact h16
  · rw [gradient_identity_6, hessian_identity_6_17]; exact h7501

theorem hessian_row_7 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨7, by decide⟩).diff k) (hessianBalls ⟨7, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_7, hessian_identity_7_0]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_1]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_2]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_3]; exact h7669
  · rw [gradient_identity_7, hessian_identity_7_4]; exact h7857
  · rw [gradient_identity_7, hessian_identity_7_5]; exact h7922
  · rw [gradient_identity_7, hessian_identity_7_6]; exact h8089
  · rw [gradient_identity_7, hessian_identity_7_7]; exact h8279
  · rw [gradient_identity_7, hessian_identity_7_8]; exact h8344
  · rw [gradient_identity_7, hessian_identity_7_9]; exact h8511
  · rw [gradient_identity_7, hessian_identity_7_10]; exact h8673
  · rw [gradient_identity_7, hessian_identity_7_11]; exact h8740
  · rw [gradient_identity_7, hessian_identity_7_12]; exact h817
  · rw [gradient_identity_7, hessian_identity_7_13]; exact h8745
  · rw [gradient_identity_7, hessian_identity_7_14]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_15]; exact h8912
  · rw [gradient_identity_7, hessian_identity_7_16]; exact h16
  · rw [gradient_identity_7, hessian_identity_7_17]; exact h8916

theorem hessian_row_8 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨8, by decide⟩).diff k) (hessianBalls ⟨8, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_8, hessian_identity_8_0]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_1]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_2]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_3]; exact h8982
  · rw [gradient_identity_8, hessian_identity_8_4]; exact h9047
  · rw [gradient_identity_8, hessian_identity_8_5]; exact h9133
  · rw [gradient_identity_8, hessian_identity_8_6]; exact h9198
  · rw [gradient_identity_8, hessian_identity_8_7]; exact h9263
  · rw [gradient_identity_8, hessian_identity_8_8]; exact h9351
  · rw [gradient_identity_8, hessian_identity_8_9]; exact h9416
  · rw [gradient_identity_8, hessian_identity_8_10]; exact h9481
  · rw [gradient_identity_8, hessian_identity_8_11]; exact h9541
  · rw [gradient_identity_8, hessian_identity_8_12]; exact h864
  · rw [gradient_identity_8, hessian_identity_8_13]; exact h9542
  · rw [gradient_identity_8, hessian_identity_8_14]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_15]; exact h9607
  · rw [gradient_identity_8, hessian_identity_8_16]; exact h16
  · rw [gradient_identity_8, hessian_identity_8_17]; exact h9608

theorem hessian_row_9 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨9, by decide⟩).diff k) (hessianBalls ⟨9, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_9, hessian_identity_9_0]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_1]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_2]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_3]; exact h9878
  · rw [gradient_identity_9, hessian_identity_9_4]; exact h10045
  · rw [gradient_identity_9, hessian_identity_9_5]; exact h10110
  · rw [gradient_identity_9, hessian_identity_9_6]; exact h10374
  · rw [gradient_identity_9, hessian_identity_9_7]; exact h10541
  · rw [gradient_identity_9, hessian_identity_9_8]; exact h10606
  · rw [gradient_identity_9, hessian_identity_9_9]; exact h10884
  · rw [gradient_identity_9, hessian_identity_9_10]; exact h11053
  · rw [gradient_identity_9, hessian_identity_9_11]; exact h11120
  · rw [gradient_identity_9, hessian_identity_9_12]; exact h1008
  · rw [gradient_identity_9, hessian_identity_9_13]; exact h11127
  · rw [gradient_identity_9, hessian_identity_9_14]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_15]; exact h11404
  · rw [gradient_identity_9, hessian_identity_9_16]; exact h16
  · rw [gradient_identity_9, hessian_identity_9_17]; exact h11410

theorem hessian_row_10 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨10, by decide⟩).diff k) (hessianBalls ⟨10, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_10, hessian_identity_10_0]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_1]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_2]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_3]; exact h11579
  · rw [gradient_identity_10, hessian_identity_10_4]; exact h11741
  · rw [gradient_identity_10, hessian_identity_10_5]; exact h11806
  · rw [gradient_identity_10, hessian_identity_10_6]; exact h11975
  · rw [gradient_identity_10, hessian_identity_10_7]; exact h12137
  · rw [gradient_identity_10, hessian_identity_10_8]; exact h12202
  · rw [gradient_identity_10, hessian_identity_10_9]; exact h12371
  · rw [gradient_identity_10, hessian_identity_10_10]; exact h12540
  · rw [gradient_identity_10, hessian_identity_10_11]; exact h12607
  · rw [gradient_identity_10, hessian_identity_10_12]; exact h1098
  · rw [gradient_identity_10, hessian_identity_10_13]; exact h12612
  · rw [gradient_identity_10, hessian_identity_10_14]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_15]; exact h12781
  · rw [gradient_identity_10, hessian_identity_10_16]; exact h16
  · rw [gradient_identity_10, hessian_identity_10_17]; exact h12785

theorem hessian_row_11 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨11, by decide⟩).diff k) (hessianBalls ⟨11, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_11, hessian_identity_11_0]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_1]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_2]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_3]; exact h12852
  · rw [gradient_identity_11, hessian_identity_11_4]; exact h12919
  · rw [gradient_identity_11, hessian_identity_11_5]; exact h12979
  · rw [gradient_identity_11, hessian_identity_11_6]; exact h13046
  · rw [gradient_identity_11, hessian_identity_11_7]; exact h13113
  · rw [gradient_identity_11, hessian_identity_11_8]; exact h13173
  · rw [gradient_identity_11, hessian_identity_11_9]; exact h13240
  · rw [gradient_identity_11, hessian_identity_11_10]; exact h13307
  · rw [gradient_identity_11, hessian_identity_11_11]; exact h13374
  · rw [gradient_identity_11, hessian_identity_11_12]; exact h1134
  · rw [gradient_identity_11, hessian_identity_11_13]; exact h13375
  · rw [gradient_identity_11, hessian_identity_11_14]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_15]; exact h13442
  · rw [gradient_identity_11, hessian_identity_11_16]; exact h16
  · rw [gradient_identity_11, hessian_identity_11_17]; exact h13443

theorem hessian_row_12 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨12, by decide⟩).diff k) (hessianBalls ⟨12, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_12, hessian_identity_12_0]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_1]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_2]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_3]; exact h413
  · rw [gradient_identity_12, hessian_identity_12_4]; exact h514
  · rw [gradient_identity_12, hessian_identity_12_5]; exact h561
  · rw [gradient_identity_12, hessian_identity_12_6]; exact h716
  · rw [gradient_identity_12, hessian_identity_12_7]; exact h817
  · rw [gradient_identity_12, hessian_identity_12_8]; exact h864
  · rw [gradient_identity_12, hessian_identity_12_9]; exact h1008
  · rw [gradient_identity_12, hessian_identity_12_10]; exact h1098
  · rw [gradient_identity_12, hessian_identity_12_11]; exact h1134
  · rw [gradient_identity_12, hessian_identity_12_12]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_13]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_14]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_15]; exact h1306
  · rw [gradient_identity_12, hessian_identity_12_16]; exact h16
  · rw [gradient_identity_12, hessian_identity_12_17]; exact h16

theorem hessian_row_13 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨13, by decide⟩).diff k) (hessianBalls ⟨13, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_13, hessian_identity_13_0]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_1]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_2]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_3]; exact h13449
  · rw [gradient_identity_13, hessian_identity_13_4]; exact h13454
  · rw [gradient_identity_13, hessian_identity_13_5]; exact h13455
  · rw [gradient_identity_13, hessian_identity_13_6]; exact h13461
  · rw [gradient_identity_13, hessian_identity_13_7]; exact h13466
  · rw [gradient_identity_13, hessian_identity_13_8]; exact h13467
  · rw [gradient_identity_13, hessian_identity_13_9]; exact h13473
  · rw [gradient_identity_13, hessian_identity_13_10]; exact h13478
  · rw [gradient_identity_13, hessian_identity_13_11]; exact h13479
  · rw [gradient_identity_13, hessian_identity_13_12]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_13]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_14]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_15]; exact h13486
  · rw [gradient_identity_13, hessian_identity_13_16]; exact h16
  · rw [gradient_identity_13, hessian_identity_13_17]; exact h16

theorem hessian_row_14 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨14, by decide⟩).diff k) (hessianBalls ⟨14, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_14, hessian_identity_14_0]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_1]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_2]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_3]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_4]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_5]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_6]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_7]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_8]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_9]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_10]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_11]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_12]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_13]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_14]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_15]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_16]; exact h16
  · rw [gradient_identity_14, hessian_identity_14_17]; exact h16

theorem hessian_row_15 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨15, by decide⟩).diff k) (hessianBalls ⟨15, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_15, hessian_identity_15_0]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_1]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_2]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_3]; exact h13764
  · rw [gradient_identity_15, hessian_identity_15_4]; exact h13931
  · rw [gradient_identity_15, hessian_identity_15_5]; exact h13996
  · rw [gradient_identity_15, hessian_identity_15_6]; exact h14265
  · rw [gradient_identity_15, hessian_identity_15_7]; exact h14432
  · rw [gradient_identity_15, hessian_identity_15_8]; exact h14497
  · rw [gradient_identity_15, hessian_identity_15_9]; exact h14768
  · rw [gradient_identity_15, hessian_identity_15_10]; exact h14937
  · rw [gradient_identity_15, hessian_identity_15_11]; exact h15004
  · rw [gradient_identity_15, hessian_identity_15_12]; exact h1306
  · rw [gradient_identity_15, hessian_identity_15_13]; exact h15010
  · rw [gradient_identity_15, hessian_identity_15_14]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_15]; exact h15340
  · rw [gradient_identity_15, hessian_identity_15_16]; exact h16
  · rw [gradient_identity_15, hessian_identity_15_17]; exact h15346

theorem hessian_row_16 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨16, by decide⟩).diff k) (hessianBalls ⟨16, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_16, hessian_identity_16_0]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_1]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_2]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_3]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_4]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_5]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_6]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_7]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_8]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_9]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_10]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_11]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_12]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_13]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_14]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_15]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_16]; exact h16
  · rw [gradient_identity_16, hessian_identity_16_17]; exact h16

theorem hessian_row_17 : ∀ k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff ⟨17, by decide⟩).diff k) (hessianBalls ⟨17, by decide⟩ k) := by
  rw [← model_identity]
  intro k
  fin_cases k
  · rw [gradient_identity_17, hessian_identity_17_0]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_1]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_2]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_3]; exact h15351
  · rw [gradient_identity_17, hessian_identity_17_4]; exact h15355
  · rw [gradient_identity_17, hessian_identity_17_5]; exact h15356
  · rw [gradient_identity_17, hessian_identity_17_6]; exact h15361
  · rw [gradient_identity_17, hessian_identity_17_7]; exact h15365
  · rw [gradient_identity_17, hessian_identity_17_8]; exact h15366
  · rw [gradient_identity_17, hessian_identity_17_9]; exact h15371
  · rw [gradient_identity_17, hessian_identity_17_10]; exact h15375
  · rw [gradient_identity_17, hessian_identity_17_11]; exact h15376
  · rw [gradient_identity_17, hessian_identity_17_12]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_13]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_14]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_15]; exact h15381
  · rw [gradient_identity_17, hessian_identity_17_16]; exact h16
  · rw [gradient_identity_17, hessian_identity_17_17]; exact h16

theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩).diff j).diff k) (hessianBalls j k) := by
  intro j
  fin_cases j
  · exact hessian_row_0
  · exact hessian_row_1
  · exact hessian_row_2
  · exact hessian_row_3
  · exact hessian_row_4
  · exact hessian_row_5
  · exact hessian_row_6
  · exact hessian_row_7
  · exact hessian_row_8
  · exact hessian_row_9
  · exact hessian_row_10
  · exact hessian_row_11
  · exact hessian_row_12
  · exact hessian_row_13
  · exact hessian_row_14
  · exact hessian_row_15
  · exact hessian_row_16
  · exact hessian_row_17

#print axioms optical_enclosure

end Risley.P3NineS000A1Box
