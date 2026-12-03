import Risley.P3NineS112A0PointPart000

namespace Risley.P3NineS112A0Point

open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure

set_option maxRecDepth 100000

set_option maxHeartbeats 0

set_option linter.style.longLine false

set_option linter.style.setOption false

theorem derivative_165_5 : e165.diff ⟨5, by decide⟩ = e843 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_5).trans (by with_unfolding_all rfl)

theorem derivative_166_5 : e166.diff ⟨5, by decide⟩ = e845 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_5) (congrArg (Expr.smartMul e158) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_167_5 : e167.diff ⟨5, by decide⟩ = e848 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_5) (congrArg (Expr.smartMul e143) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_168_5 : e168.diff ⟨5, by decide⟩ = e849 := (congrArg₂ Expr.smartAdd derivative_166_5 derivative_167_5).trans (by with_unfolding_all rfl)

theorem derivative_180_5 : e180.diff ⟨5, by decide⟩ = e851 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_5) (congrArg (Expr.smartMul e172) derivative_168_5)).trans (by with_unfolding_all rfl)

theorem derivative_181_5 : e181.diff ⟨5, by decide⟩ = e852 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_5).trans (by with_unfolding_all rfl)

theorem derivative_179_5 : e179.diff ⟨5, by decide⟩ = e854 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_5) (congrArg (Expr.smartMul e165) derivative_154_5)).trans (by with_unfolding_all rfl)

theorem derivative_182_5 : e182.diff ⟨5, by decide⟩ = e856 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_5) (congrArg (Expr.smartMul e181) derivative_179_5)).trans (by with_unfolding_all rfl)

theorem derivative_187_5 : e187.diff ⟨5, by decide⟩ = e857 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_5) (congrArg (Expr.smartMul e186) derivative_182_5)).trans (by with_unfolding_all rfl)

theorem derivative_177_5 : e177.diff ⟨5, by decide⟩ = e858 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_5).trans (by with_unfolding_all rfl)

theorem derivative_173_5 : e173.diff ⟨5, by decide⟩ = e862 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_5) (congrArg (Expr.smartMul e158) derivative_161_5)).trans (by with_unfolding_all rfl)

theorem derivative_174_5 : e174.diff ⟨5, by decide⟩ = e865 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_5) (congrArg (Expr.smartMul e143) derivative_165_5)).trans (by with_unfolding_all rfl)

theorem derivative_175_5 : e175.diff ⟨5, by decide⟩ = e866 := (congrArg Expr.smartNeg derivative_174_5).trans (by with_unfolding_all rfl)

theorem derivative_176_5 : e176.diff ⟨5, by decide⟩ = e867 := (congrArg₂ Expr.smartAdd derivative_173_5 derivative_175_5).trans (by with_unfolding_all rfl)

theorem derivative_178_5 : e178.diff ⟨5, by decide⟩ = e869 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_5) (congrArg (Expr.smartMul e177) derivative_176_5)).trans (by with_unfolding_all rfl)

theorem derivative_188_5 : e188.diff ⟨5, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_5 : e189.diff ⟨5, by decide⟩ = e870 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_5) (congrArg (Expr.smartMul e178) derivative_188_5)).trans (by with_unfolding_all rfl)

theorem derivative_190_5 : e190.diff ⟨5, by decide⟩ = e871 := (congrArg₂ Expr.smartAdd derivative_187_5 derivative_189_5).trans (by with_unfolding_all rfl)

theorem derivative_9_6 : e9.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_6 : e3.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_6 : e1.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_6 : e0.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_6 : e2.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_6) (congrArg (Expr.smartMul e1) derivative_0_6)).trans (by with_unfolding_all rfl)

theorem derivative_4_6 : e4.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_6) (congrArg (Expr.smartMul e3) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_6_6 : e6.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_6).trans (by with_unfolding_all rfl)

theorem derivative_7_6 : e7.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_6).trans (by with_unfolding_all rfl)

theorem derivative_5_6 : e5.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_6).trans (by with_unfolding_all rfl)

theorem derivative_8_6 : e8.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_6) (congrArg (Expr.smartMul e7) derivative_5_6)).trans (by with_unfolding_all rfl)

theorem derivative_10_6 : e10.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_6 : e11.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_6) (congrArg (Expr.smartMul e8) derivative_10_6)).trans (by with_unfolding_all rfl)

theorem derivative_12_6 : e12.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_6 derivative_11_6).trans (by with_unfolding_all rfl)

theorem derivative_33_6 : e33.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_6 : e34.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_6) (congrArg (Expr.smartMul e33) derivative_33_6)).trans (by with_unfolding_all rfl)

theorem derivative_27_6 : e27.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_6 : e28.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_6) (congrArg (Expr.smartMul e8) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_29_6 : e29.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_28_6).trans (by with_unfolding_all rfl)

theorem derivative_30_6 : e30.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_6).trans (by with_unfolding_all rfl)

theorem derivative_31_6 : e31.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_6).trans (by with_unfolding_all rfl)

theorem derivative_32_6 : e32.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_6) (congrArg (Expr.smartMul e31) derivative_8_6)).trans (by with_unfolding_all rfl)

theorem derivative_35_6 : e35.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_6) (congrArg (Expr.smartMul e32) derivative_32_6)).trans (by with_unfolding_all rfl)

theorem derivative_36_6 : e36.diff ⟨6, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_6).trans (by with_unfolding_all rfl)

theorem derivative_37_6 : e37.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_6 derivative_36_6).trans (by with_unfolding_all rfl)

theorem derivative_38_6 : e38.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_6).trans (by with_unfolding_all rfl)

theorem derivative_69_6 : e69.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_6).trans (by with_unfolding_all rfl)

theorem derivative_67_6 : e67.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_6 : e68.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_6) (congrArg (Expr.smartMul e32) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_70_6 : e70.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_6) (congrArg (Expr.smartMul e69) derivative_68_6)).trans (by with_unfolding_all rfl)

theorem derivative_71_6 : e71.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_6 derivative_70_6).trans (by with_unfolding_all rfl)

theorem derivative_16_6 : e16.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_6 : e15.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_6 : e17.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_6) (congrArg (Expr.smartMul e16) derivative_15_6)).trans (by with_unfolding_all rfl)

theorem derivative_13_6 : e13.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_6 : e14.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_6) (congrArg (Expr.smartMul e0) derivative_13_6)).trans (by with_unfolding_all rfl)

theorem derivative_18_6 : e18.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_6) (congrArg (Expr.smartMul e17) derivative_14_6)).trans (by with_unfolding_all rfl)

theorem derivative_19_6 : e19.diff ⟨6, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_20_6 : e20.diff ⟨6, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_6) (congrArg (Expr.smartMul e19) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_21_6 : e21.diff ⟨6, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd derivative_18_6 derivative_20_6).trans (by with_unfolding_all rfl)

theorem derivative_25_6 : e25.diff ⟨6, by decide⟩ = e872 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_6).trans (by with_unfolding_all rfl)

theorem derivative_22_6 : e22.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_6 : e23.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_6) (congrArg (Expr.smartMul e22) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_24_6 : e24.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_6).trans (by with_unfolding_all rfl)

theorem derivative_26_6 : e26.diff ⟨6, by decide⟩ = e873 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_6) (congrArg (Expr.smartMul e25) derivative_24_6)).trans (by with_unfolding_all rfl)

theorem derivative_39_6 : e39.diff ⟨6, by decide⟩ = e875 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_6) (congrArg (Expr.smartMul e26) derivative_26_6)).trans (by with_unfolding_all rfl)

theorem derivative_40_6 : e40.diff ⟨6, by decide⟩ = e876 := (congrArg Expr.smartNeg derivative_39_6).trans (by with_unfolding_all rfl)

theorem derivative_41_6 : e41.diff ⟨6, by decide⟩ = e876 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_40_6).trans (by with_unfolding_all rfl)

theorem derivative_42_6 : e42.diff ⟨6, by decide⟩ = e877 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_6).trans (by with_unfolding_all rfl)

theorem derivative_53_6 : e53.diff ⟨6, by decide⟩ = e878 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_6) (congrArg (Expr.smartMul e42) derivative_38_6)).trans (by with_unfolding_all rfl)

theorem derivative_54_6 : e54.diff ⟨6, by decide⟩ = e879 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_6) (congrArg (Expr.smartMul e26) derivative_32_6)).trans (by with_unfolding_all rfl)

theorem derivative_55_6 : e55.diff ⟨6, by decide⟩ = e880 := (congrArg Expr.smartNeg derivative_54_6).trans (by with_unfolding_all rfl)

theorem derivative_56_6 : e56.diff ⟨6, by decide⟩ = e881 := (congrArg₂ Expr.smartAdd derivative_53_6 derivative_55_6).trans (by with_unfolding_all rfl)

theorem derivative_43_6 : e43.diff ⟨6, by decide⟩ = e884 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_6) (congrArg (Expr.smartMul e42) derivative_32_6)).trans (by with_unfolding_all rfl)

theorem derivative_44_6 : e44.diff ⟨6, by decide⟩ = e885 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_6) (congrArg (Expr.smartMul e26) derivative_38_6)).trans (by with_unfolding_all rfl)

theorem derivative_45_6 : e45.diff ⟨6, by decide⟩ = e886 := (congrArg₂ Expr.smartAdd derivative_43_6 derivative_44_6).trans (by with_unfolding_all rfl)

theorem derivative_46_6 : e46.diff ⟨6, by decide⟩ = e888 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_6) (congrArg (Expr.smartMul e45) derivative_45_6)).trans (by with_unfolding_all rfl)

theorem derivative_47_6 : e47.diff ⟨6, by decide⟩ = e889 := (congrArg Expr.smartNeg derivative_46_6).trans (by with_unfolding_all rfl)

theorem derivative_48_6 : e48.diff ⟨6, by decide⟩ = e889 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_47_6).trans (by with_unfolding_all rfl)

theorem derivative_49_6 : e49.diff ⟨6, by decide⟩ = e890 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_6).trans (by with_unfolding_all rfl)

theorem derivative_50_6 : e50.diff ⟨6, by decide⟩ = e892 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_6) (congrArg (Expr.smartMul e42) derivative_49_6)).trans (by with_unfolding_all rfl)

theorem derivative_51_6 : e51.diff ⟨6, by decide⟩ = e895 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_6) (congrArg (Expr.smartMul e26) derivative_45_6)).trans (by with_unfolding_all rfl)

theorem derivative_52_6 : e52.diff ⟨6, by decide⟩ = e896 := (congrArg₂ Expr.smartAdd derivative_50_6 derivative_51_6).trans (by with_unfolding_all rfl)

theorem derivative_64_6 : e64.diff ⟨6, by decide⟩ = e898 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_6) (congrArg (Expr.smartMul e56) derivative_52_6)).trans (by with_unfolding_all rfl)

theorem derivative_65_6 : e65.diff ⟨6, by decide⟩ = e899 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_6).trans (by with_unfolding_all rfl)

theorem derivative_63_6 : e63.diff ⟨6, by decide⟩ = e901 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_6) (congrArg (Expr.smartMul e49) derivative_38_6)).trans (by with_unfolding_all rfl)

theorem derivative_66_6 : e66.diff ⟨6, by decide⟩ = e903 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_6) (congrArg (Expr.smartMul e65) derivative_63_6)).trans (by with_unfolding_all rfl)

theorem derivative_72_6 : e72.diff ⟨6, by decide⟩ = e904 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_6) (congrArg (Expr.smartMul e71) derivative_66_6)).trans (by with_unfolding_all rfl)

theorem derivative_61_6 : e61.diff ⟨6, by decide⟩ = e905 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_6).trans (by with_unfolding_all rfl)

theorem derivative_57_6 : e57.diff ⟨6, by decide⟩ = e909 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_6) (congrArg (Expr.smartMul e42) derivative_45_6)).trans (by with_unfolding_all rfl)

theorem derivative_58_6 : e58.diff ⟨6, by decide⟩ = e912 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_6) (congrArg (Expr.smartMul e26) derivative_49_6)).trans (by with_unfolding_all rfl)

theorem derivative_59_6 : e59.diff ⟨6, by decide⟩ = e913 := (congrArg Expr.smartNeg derivative_58_6).trans (by with_unfolding_all rfl)

theorem derivative_60_6 : e60.diff ⟨6, by decide⟩ = e914 := (congrArg₂ Expr.smartAdd derivative_57_6 derivative_59_6).trans (by with_unfolding_all rfl)

theorem derivative_62_6 : e62.diff ⟨6, by decide⟩ = e916 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_6) (congrArg (Expr.smartMul e61) derivative_60_6)).trans (by with_unfolding_all rfl)

theorem derivative_73_6 : e73.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_6 : e74.diff ⟨6, by decide⟩ = e917 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_6) (congrArg (Expr.smartMul e62) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_75_6 : e75.diff ⟨6, by decide⟩ = e918 := (congrArg₂ Expr.smartAdd derivative_72_6 derivative_74_6).trans (by with_unfolding_all rfl)

theorem derivative_92_6 : e92.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_6 : e93.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_6) (congrArg (Expr.smartMul e92) derivative_92_6)).trans (by with_unfolding_all rfl)

theorem derivative_87_6 : e87.diff ⟨6, by decide⟩ = e920 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_6) (congrArg (Expr.smartMul e62) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_88_6 : e88.diff ⟨6, by decide⟩ = e920 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_87_6).trans (by with_unfolding_all rfl)

theorem derivative_89_6 : e89.diff ⟨6, by decide⟩ = e921 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_6).trans (by with_unfolding_all rfl)

theorem derivative_90_6 : e90.diff ⟨6, by decide⟩ = e922 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_6).trans (by with_unfolding_all rfl)

theorem derivative_91_6 : e91.diff ⟨6, by decide⟩ = e925 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_6) (congrArg (Expr.smartMul e90) derivative_62_6)).trans (by with_unfolding_all rfl)

theorem derivative_94_6 : e94.diff ⟨6, by decide⟩ = e927 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_6) (congrArg (Expr.smartMul e91) derivative_91_6)).trans (by with_unfolding_all rfl)

theorem derivative_95_6 : e95.diff ⟨6, by decide⟩ = e928 := (congrArg Expr.smartNeg derivative_94_6).trans (by with_unfolding_all rfl)

theorem derivative_96_6 : e96.diff ⟨6, by decide⟩ = e928 := (congrArg₂ Expr.smartAdd derivative_93_6 derivative_95_6).trans (by with_unfolding_all rfl)

theorem derivative_97_6 : e97.diff ⟨6, by decide⟩ = e929 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_6).trans (by with_unfolding_all rfl)

theorem derivative_127_6 : e127.diff ⟨6, by decide⟩ = e930 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_6).trans (by with_unfolding_all rfl)

theorem derivative_126_6 : e126.diff ⟨6, by decide⟩ = e932 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_6) (congrArg (Expr.smartMul e91) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_128_6 : e128.diff ⟨6, by decide⟩ = e934 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_6) (congrArg (Expr.smartMul e127) derivative_126_6)).trans (by with_unfolding_all rfl)

theorem derivative_129_6 : e129.diff ⟨6, by decide⟩ = e935 := (congrArg₂ Expr.smartAdd derivative_75_6 derivative_128_6).trans (by with_unfolding_all rfl)

theorem derivative_76_6 : e76.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_6 : e77.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_6) (congrArg (Expr.smartMul e16) derivative_76_6)).trans (by with_unfolding_all rfl)

theorem derivative_78_6 : e78.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_6) (congrArg (Expr.smartMul e77) derivative_14_6)).trans (by with_unfolding_all rfl)

theorem derivative_79_6 : e79.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_6 : e80.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_6) (congrArg (Expr.smartMul e79) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_81_6 : e81.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_6 derivative_80_6).trans (by with_unfolding_all rfl)

theorem derivative_85_6 : e85.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_6).trans (by with_unfolding_all rfl)

theorem derivative_82_6 : e82.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_6 : e83.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_6) (congrArg (Expr.smartMul e82) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_84_6 : e84.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_6).trans (by with_unfolding_all rfl)

theorem derivative_86_6 : e86.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_6) (congrArg (Expr.smartMul e85) derivative_84_6)).trans (by with_unfolding_all rfl)

theorem derivative_98_6 : e98.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_6) (congrArg (Expr.smartMul e86) derivative_86_6)).trans (by with_unfolding_all rfl)

theorem derivative_99_6 : e99.diff ⟨6, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_6).trans (by with_unfolding_all rfl)

theorem derivative_100_6 : e100.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_99_6).trans (by with_unfolding_all rfl)

theorem derivative_101_6 : e101.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_6).trans (by with_unfolding_all rfl)

theorem derivative_112_6 : e112.diff ⟨6, by decide⟩ = e937 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_6) (congrArg (Expr.smartMul e101) derivative_97_6)).trans (by with_unfolding_all rfl)

theorem derivative_113_6 : e113.diff ⟨6, by decide⟩ = e938 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_6) (congrArg (Expr.smartMul e86) derivative_91_6)).trans (by with_unfolding_all rfl)

theorem derivative_114_6 : e114.diff ⟨6, by decide⟩ = e939 := (congrArg Expr.smartNeg derivative_113_6).trans (by with_unfolding_all rfl)

theorem derivative_115_6 : e115.diff ⟨6, by decide⟩ = e940 := (congrArg₂ Expr.smartAdd derivative_112_6 derivative_114_6).trans (by with_unfolding_all rfl)

theorem derivative_102_6 : e102.diff ⟨6, by decide⟩ = e942 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_6) (congrArg (Expr.smartMul e101) derivative_91_6)).trans (by with_unfolding_all rfl)

theorem derivative_103_6 : e103.diff ⟨6, by decide⟩ = e943 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_6) (congrArg (Expr.smartMul e86) derivative_97_6)).trans (by with_unfolding_all rfl)

theorem derivative_104_6 : e104.diff ⟨6, by decide⟩ = e944 := (congrArg₂ Expr.smartAdd derivative_102_6 derivative_103_6).trans (by with_unfolding_all rfl)

theorem derivative_105_6 : e105.diff ⟨6, by decide⟩ = e946 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_6) (congrArg (Expr.smartMul e104) derivative_104_6)).trans (by with_unfolding_all rfl)

theorem derivative_106_6 : e106.diff ⟨6, by decide⟩ = e947 := (congrArg Expr.smartNeg derivative_105_6).trans (by with_unfolding_all rfl)

theorem derivative_107_6 : e107.diff ⟨6, by decide⟩ = e947 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_106_6).trans (by with_unfolding_all rfl)

theorem derivative_108_6 : e108.diff ⟨6, by decide⟩ = e948 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_6).trans (by with_unfolding_all rfl)

theorem derivative_109_6 : e109.diff ⟨6, by decide⟩ = e949 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_6) (congrArg (Expr.smartMul e101) derivative_108_6)).trans (by with_unfolding_all rfl)

theorem derivative_110_6 : e110.diff ⟨6, by decide⟩ = e950 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_6) (congrArg (Expr.smartMul e86) derivative_104_6)).trans (by with_unfolding_all rfl)

theorem derivative_111_6 : e111.diff ⟨6, by decide⟩ = e951 := (congrArg₂ Expr.smartAdd derivative_109_6 derivative_110_6).trans (by with_unfolding_all rfl)

theorem derivative_123_6 : e123.diff ⟨6, by decide⟩ = e953 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_6) (congrArg (Expr.smartMul e115) derivative_111_6)).trans (by with_unfolding_all rfl)

theorem derivative_124_6 : e124.diff ⟨6, by decide⟩ = e954 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_6).trans (by with_unfolding_all rfl)

theorem derivative_122_6 : e122.diff ⟨6, by decide⟩ = e958 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_6) (congrArg (Expr.smartMul e108) derivative_97_6)).trans (by with_unfolding_all rfl)

theorem derivative_125_6 : e125.diff ⟨6, by decide⟩ = e960 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_6) (congrArg (Expr.smartMul e124) derivative_122_6)).trans (by with_unfolding_all rfl)

theorem derivative_130_6 : e130.diff ⟨6, by decide⟩ = e962 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_6) (congrArg (Expr.smartMul e129) derivative_125_6)).trans (by with_unfolding_all rfl)

theorem derivative_120_6 : e120.diff ⟨6, by decide⟩ = e963 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_6).trans (by with_unfolding_all rfl)

theorem derivative_116_6 : e116.diff ⟨6, by decide⟩ = e965 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_6) (congrArg (Expr.smartMul e101) derivative_104_6)).trans (by with_unfolding_all rfl)

theorem derivative_117_6 : e117.diff ⟨6, by decide⟩ = e966 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_6) (congrArg (Expr.smartMul e86) derivative_108_6)).trans (by with_unfolding_all rfl)

theorem derivative_118_6 : e118.diff ⟨6, by decide⟩ = e967 := (congrArg Expr.smartNeg derivative_117_6).trans (by with_unfolding_all rfl)

theorem derivative_119_6 : e119.diff ⟨6, by decide⟩ = e968 := (congrArg₂ Expr.smartAdd derivative_116_6 derivative_118_6).trans (by with_unfolding_all rfl)

theorem derivative_121_6 : e121.diff ⟨6, by decide⟩ = e970 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_6) (congrArg (Expr.smartMul e120) derivative_119_6)).trans (by with_unfolding_all rfl)

theorem derivative_131_6 : e131.diff ⟨6, by decide⟩ = e971 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_6) (congrArg (Expr.smartMul e121) derivative_73_6)).trans (by with_unfolding_all rfl)

theorem derivative_132_6 : e132.diff ⟨6, by decide⟩ = e972 := (congrArg₂ Expr.smartAdd derivative_130_6 derivative_131_6).trans (by with_unfolding_all rfl)

theorem derivative_149_6 : e149.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_6 : e150.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_6) (congrArg (Expr.smartMul e149) derivative_149_6)).trans (by with_unfolding_all rfl)

theorem derivative_144_6 : e144.diff ⟨6, by decide⟩ = e974 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_6) (congrArg (Expr.smartMul e121) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_145_6 : e145.diff ⟨6, by decide⟩ = e974 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_144_6).trans (by with_unfolding_all rfl)

theorem derivative_146_6 : e146.diff ⟨6, by decide⟩ = e975 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_6).trans (by with_unfolding_all rfl)

theorem derivative_147_6 : e147.diff ⟨6, by decide⟩ = e976 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_6).trans (by with_unfolding_all rfl)

theorem derivative_148_6 : e148.diff ⟨6, by decide⟩ = e979 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_6) (congrArg (Expr.smartMul e147) derivative_121_6)).trans (by with_unfolding_all rfl)

theorem derivative_151_6 : e151.diff ⟨6, by decide⟩ = e981 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_6) (congrArg (Expr.smartMul e148) derivative_148_6)).trans (by with_unfolding_all rfl)

theorem derivative_152_6 : e152.diff ⟨6, by decide⟩ = e982 := (congrArg Expr.smartNeg derivative_151_6).trans (by with_unfolding_all rfl)

theorem derivative_153_6 : e153.diff ⟨6, by decide⟩ = e982 := (congrArg₂ Expr.smartAdd derivative_150_6 derivative_152_6).trans (by with_unfolding_all rfl)

theorem derivative_154_6 : e154.diff ⟨6, by decide⟩ = e983 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_6).trans (by with_unfolding_all rfl)

theorem derivative_184_6 : e184.diff ⟨6, by decide⟩ = e984 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_6).trans (by with_unfolding_all rfl)

theorem derivative_183_6 : e183.diff ⟨6, by decide⟩ = e986 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_6) (congrArg (Expr.smartMul e148) derivative_67_6)).trans (by with_unfolding_all rfl)

theorem derivative_185_6 : e185.diff ⟨6, by decide⟩ = e988 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_6) (congrArg (Expr.smartMul e184) derivative_183_6)).trans (by with_unfolding_all rfl)

theorem derivative_186_6 : e186.diff ⟨6, by decide⟩ = e989 := (congrArg₂ Expr.smartAdd derivative_132_6 derivative_185_6).trans (by with_unfolding_all rfl)

theorem derivative_133_6 : e133.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_6 : e134.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_6) (congrArg (Expr.smartMul e16) derivative_133_6)).trans (by with_unfolding_all rfl)

theorem derivative_135_6 : e135.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_6) (congrArg (Expr.smartMul e134) derivative_14_6)).trans (by with_unfolding_all rfl)

theorem derivative_136_6 : e136.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_6 : e137.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_6) (congrArg (Expr.smartMul e136) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_138_6 : e138.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_6 derivative_137_6).trans (by with_unfolding_all rfl)

theorem derivative_142_6 : e142.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_6).trans (by with_unfolding_all rfl)

theorem derivative_139_6 : e139.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_6 : e140.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_6) (congrArg (Expr.smartMul e139) derivative_2_6)).trans (by with_unfolding_all rfl)

theorem derivative_141_6 : e141.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_6).trans (by with_unfolding_all rfl)

theorem derivative_143_6 : e143.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_6) (congrArg (Expr.smartMul e142) derivative_141_6)).trans (by with_unfolding_all rfl)

theorem derivative_155_6 : e155.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_6) (congrArg (Expr.smartMul e143) derivative_143_6)).trans (by with_unfolding_all rfl)

theorem derivative_156_6 : e156.diff ⟨6, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_6).trans (by with_unfolding_all rfl)

theorem derivative_157_6 : e157.diff ⟨6, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_156_6).trans (by with_unfolding_all rfl)

theorem derivative_158_6 : e158.diff ⟨6, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_6).trans (by with_unfolding_all rfl)

theorem derivative_169_6 : e169.diff ⟨6, by decide⟩ = e991 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_6) (congrArg (Expr.smartMul e158) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_170_6 : e170.diff ⟨6, by decide⟩ = e992 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_6) (congrArg (Expr.smartMul e143) derivative_148_6)).trans (by with_unfolding_all rfl)

theorem derivative_171_6 : e171.diff ⟨6, by decide⟩ = e993 := (congrArg Expr.smartNeg derivative_170_6).trans (by with_unfolding_all rfl)

theorem derivative_172_6 : e172.diff ⟨6, by decide⟩ = e994 := (congrArg₂ Expr.smartAdd derivative_169_6 derivative_171_6).trans (by with_unfolding_all rfl)

theorem derivative_159_6 : e159.diff ⟨6, by decide⟩ = e996 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_6) (congrArg (Expr.smartMul e158) derivative_148_6)).trans (by with_unfolding_all rfl)

theorem derivative_160_6 : e160.diff ⟨6, by decide⟩ = e997 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_6) (congrArg (Expr.smartMul e143) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_161_6 : e161.diff ⟨6, by decide⟩ = e998 := (congrArg₂ Expr.smartAdd derivative_159_6 derivative_160_6).trans (by with_unfolding_all rfl)

theorem derivative_162_6 : e162.diff ⟨6, by decide⟩ = e1000 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_6) (congrArg (Expr.smartMul e161) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_163_6 : e163.diff ⟨6, by decide⟩ = e1001 := (congrArg Expr.smartNeg derivative_162_6).trans (by with_unfolding_all rfl)

theorem derivative_164_6 : e164.diff ⟨6, by decide⟩ = e1001 := (congrArg₂ Expr.smartAdd derivative_27_6 derivative_163_6).trans (by with_unfolding_all rfl)

theorem derivative_165_6 : e165.diff ⟨6, by decide⟩ = e1002 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_6).trans (by with_unfolding_all rfl)

theorem derivative_166_6 : e166.diff ⟨6, by decide⟩ = e1003 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_6) (congrArg (Expr.smartMul e158) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_167_6 : e167.diff ⟨6, by decide⟩ = e1004 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_6) (congrArg (Expr.smartMul e143) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_168_6 : e168.diff ⟨6, by decide⟩ = e1005 := (congrArg₂ Expr.smartAdd derivative_166_6 derivative_167_6).trans (by with_unfolding_all rfl)

theorem derivative_180_6 : e180.diff ⟨6, by decide⟩ = e1007 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_6) (congrArg (Expr.smartMul e172) derivative_168_6)).trans (by with_unfolding_all rfl)

theorem derivative_181_6 : e181.diff ⟨6, by decide⟩ = e1008 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_6).trans (by with_unfolding_all rfl)

theorem derivative_179_6 : e179.diff ⟨6, by decide⟩ = e1012 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_6) (congrArg (Expr.smartMul e165) derivative_154_6)).trans (by with_unfolding_all rfl)

theorem derivative_182_6 : e182.diff ⟨6, by decide⟩ = e1014 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_6) (congrArg (Expr.smartMul e181) derivative_179_6)).trans (by with_unfolding_all rfl)

theorem derivative_187_6 : e187.diff ⟨6, by decide⟩ = e1016 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_6) (congrArg (Expr.smartMul e186) derivative_182_6)).trans (by with_unfolding_all rfl)

theorem derivative_177_6 : e177.diff ⟨6, by decide⟩ = e1017 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_6).trans (by with_unfolding_all rfl)

theorem derivative_173_6 : e173.diff ⟨6, by decide⟩ = e1019 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_6) (congrArg (Expr.smartMul e158) derivative_161_6)).trans (by with_unfolding_all rfl)

theorem derivative_174_6 : e174.diff ⟨6, by decide⟩ = e1020 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_6) (congrArg (Expr.smartMul e143) derivative_165_6)).trans (by with_unfolding_all rfl)

theorem derivative_175_6 : e175.diff ⟨6, by decide⟩ = e1021 := (congrArg Expr.smartNeg derivative_174_6).trans (by with_unfolding_all rfl)

theorem derivative_176_6 : e176.diff ⟨6, by decide⟩ = e1022 := (congrArg₂ Expr.smartAdd derivative_173_6 derivative_175_6).trans (by with_unfolding_all rfl)

theorem derivative_178_6 : e178.diff ⟨6, by decide⟩ = e1024 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_6) (congrArg (Expr.smartMul e177) derivative_176_6)).trans (by with_unfolding_all rfl)

theorem derivative_188_6 : e188.diff ⟨6, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_6 : e189.diff ⟨6, by decide⟩ = e1025 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_6) (congrArg (Expr.smartMul e178) derivative_188_6)).trans (by with_unfolding_all rfl)

theorem derivative_190_6 : e190.diff ⟨6, by decide⟩ = e1026 := (congrArg₂ Expr.smartAdd derivative_187_6 derivative_189_6).trans (by with_unfolding_all rfl)

theorem derivative_9_7 : e9.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_7 : e3.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_7 : e1.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_7 : e0.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_7 : e2.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_7) (congrArg (Expr.smartMul e1) derivative_0_7)).trans (by with_unfolding_all rfl)

theorem derivative_4_7 : e4.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_7) (congrArg (Expr.smartMul e3) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_6_7 : e6.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_7).trans (by with_unfolding_all rfl)

theorem derivative_7_7 : e7.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_7).trans (by with_unfolding_all rfl)

theorem derivative_5_7 : e5.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_7).trans (by with_unfolding_all rfl)

theorem derivative_8_7 : e8.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_7) (congrArg (Expr.smartMul e7) derivative_5_7)).trans (by with_unfolding_all rfl)

theorem derivative_10_7 : e10.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_7 : e11.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_7) (congrArg (Expr.smartMul e8) derivative_10_7)).trans (by with_unfolding_all rfl)

theorem derivative_12_7 : e12.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_7 derivative_11_7).trans (by with_unfolding_all rfl)

theorem derivative_33_7 : e33.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_7 : e34.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_7) (congrArg (Expr.smartMul e33) derivative_33_7)).trans (by with_unfolding_all rfl)

theorem derivative_27_7 : e27.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_7 : e28.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_7) (congrArg (Expr.smartMul e8) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_29_7 : e29.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_28_7).trans (by with_unfolding_all rfl)

theorem derivative_30_7 : e30.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_7).trans (by with_unfolding_all rfl)

theorem derivative_31_7 : e31.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_7).trans (by with_unfolding_all rfl)

theorem derivative_32_7 : e32.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_7) (congrArg (Expr.smartMul e31) derivative_8_7)).trans (by with_unfolding_all rfl)

theorem derivative_35_7 : e35.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_7) (congrArg (Expr.smartMul e32) derivative_32_7)).trans (by with_unfolding_all rfl)

theorem derivative_36_7 : e36.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_7).trans (by with_unfolding_all rfl)

theorem derivative_37_7 : e37.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_7 derivative_36_7).trans (by with_unfolding_all rfl)

theorem derivative_38_7 : e38.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_7).trans (by with_unfolding_all rfl)

theorem derivative_69_7 : e69.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_7).trans (by with_unfolding_all rfl)

theorem derivative_67_7 : e67.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_7 : e68.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_7) (congrArg (Expr.smartMul e32) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_70_7 : e70.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_7) (congrArg (Expr.smartMul e69) derivative_68_7)).trans (by with_unfolding_all rfl)

theorem derivative_71_7 : e71.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_7 derivative_70_7).trans (by with_unfolding_all rfl)

theorem derivative_16_7 : e16.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_7 : e15.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_7 : e17.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_7) (congrArg (Expr.smartMul e16) derivative_15_7)).trans (by with_unfolding_all rfl)

theorem derivative_13_7 : e13.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_7 : e14.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_7) (congrArg (Expr.smartMul e0) derivative_13_7)).trans (by with_unfolding_all rfl)

theorem derivative_18_7 : e18.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_7) (congrArg (Expr.smartMul e17) derivative_14_7)).trans (by with_unfolding_all rfl)

theorem derivative_19_7 : e19.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_7 : e20.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_7) (congrArg (Expr.smartMul e19) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_21_7 : e21.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_7 derivative_20_7).trans (by with_unfolding_all rfl)

theorem derivative_25_7 : e25.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_7).trans (by with_unfolding_all rfl)

theorem derivative_22_7 : e22.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_7 : e23.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_7) (congrArg (Expr.smartMul e22) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_24_7 : e24.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_7).trans (by with_unfolding_all rfl)

theorem derivative_26_7 : e26.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_7) (congrArg (Expr.smartMul e25) derivative_24_7)).trans (by with_unfolding_all rfl)

theorem derivative_39_7 : e39.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_7) (congrArg (Expr.smartMul e26) derivative_26_7)).trans (by with_unfolding_all rfl)

theorem derivative_40_7 : e40.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_7).trans (by with_unfolding_all rfl)

theorem derivative_41_7 : e41.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_40_7).trans (by with_unfolding_all rfl)

theorem derivative_42_7 : e42.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_7).trans (by with_unfolding_all rfl)

theorem derivative_53_7 : e53.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_7) (congrArg (Expr.smartMul e42) derivative_38_7)).trans (by with_unfolding_all rfl)

theorem derivative_54_7 : e54.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_7) (congrArg (Expr.smartMul e26) derivative_32_7)).trans (by with_unfolding_all rfl)

theorem derivative_55_7 : e55.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_7).trans (by with_unfolding_all rfl)

theorem derivative_56_7 : e56.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_7 derivative_55_7).trans (by with_unfolding_all rfl)

theorem derivative_43_7 : e43.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_7) (congrArg (Expr.smartMul e42) derivative_32_7)).trans (by with_unfolding_all rfl)

theorem derivative_44_7 : e44.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_7) (congrArg (Expr.smartMul e26) derivative_38_7)).trans (by with_unfolding_all rfl)

theorem derivative_45_7 : e45.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_7 derivative_44_7).trans (by with_unfolding_all rfl)

theorem derivative_46_7 : e46.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_7) (congrArg (Expr.smartMul e45) derivative_45_7)).trans (by with_unfolding_all rfl)

theorem derivative_47_7 : e47.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_7).trans (by with_unfolding_all rfl)

theorem derivative_48_7 : e48.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_47_7).trans (by with_unfolding_all rfl)

theorem derivative_49_7 : e49.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_7).trans (by with_unfolding_all rfl)

theorem derivative_50_7 : e50.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_7) (congrArg (Expr.smartMul e42) derivative_49_7)).trans (by with_unfolding_all rfl)

theorem derivative_51_7 : e51.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_7) (congrArg (Expr.smartMul e26) derivative_45_7)).trans (by with_unfolding_all rfl)

theorem derivative_52_7 : e52.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_7 derivative_51_7).trans (by with_unfolding_all rfl)

theorem derivative_64_7 : e64.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_7) (congrArg (Expr.smartMul e56) derivative_52_7)).trans (by with_unfolding_all rfl)

theorem derivative_65_7 : e65.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_7).trans (by with_unfolding_all rfl)

theorem derivative_63_7 : e63.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_7) (congrArg (Expr.smartMul e49) derivative_38_7)).trans (by with_unfolding_all rfl)

theorem derivative_66_7 : e66.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_7) (congrArg (Expr.smartMul e65) derivative_63_7)).trans (by with_unfolding_all rfl)

theorem derivative_72_7 : e72.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_7) (congrArg (Expr.smartMul e71) derivative_66_7)).trans (by with_unfolding_all rfl)

theorem derivative_61_7 : e61.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_7).trans (by with_unfolding_all rfl)

theorem derivative_57_7 : e57.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_7) (congrArg (Expr.smartMul e42) derivative_45_7)).trans (by with_unfolding_all rfl)

theorem derivative_58_7 : e58.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_7) (congrArg (Expr.smartMul e26) derivative_49_7)).trans (by with_unfolding_all rfl)

theorem derivative_59_7 : e59.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_7).trans (by with_unfolding_all rfl)

theorem derivative_60_7 : e60.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_7 derivative_59_7).trans (by with_unfolding_all rfl)

theorem derivative_62_7 : e62.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_7) (congrArg (Expr.smartMul e61) derivative_60_7)).trans (by with_unfolding_all rfl)

theorem derivative_73_7 : e73.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_7 : e74.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_7) (congrArg (Expr.smartMul e62) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_75_7 : e75.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_7 derivative_74_7).trans (by with_unfolding_all rfl)

theorem derivative_92_7 : e92.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_7 : e93.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_7) (congrArg (Expr.smartMul e92) derivative_92_7)).trans (by with_unfolding_all rfl)

theorem derivative_87_7 : e87.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_7) (congrArg (Expr.smartMul e62) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_88_7 : e88.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_87_7).trans (by with_unfolding_all rfl)

theorem derivative_89_7 : e89.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_7).trans (by with_unfolding_all rfl)

theorem derivative_90_7 : e90.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_7).trans (by with_unfolding_all rfl)

theorem derivative_91_7 : e91.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_7) (congrArg (Expr.smartMul e90) derivative_62_7)).trans (by with_unfolding_all rfl)

theorem derivative_94_7 : e94.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_7) (congrArg (Expr.smartMul e91) derivative_91_7)).trans (by with_unfolding_all rfl)

theorem derivative_95_7 : e95.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_7).trans (by with_unfolding_all rfl)

theorem derivative_96_7 : e96.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_7 derivative_95_7).trans (by with_unfolding_all rfl)

theorem derivative_97_7 : e97.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_7).trans (by with_unfolding_all rfl)

theorem derivative_127_7 : e127.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_7).trans (by with_unfolding_all rfl)

theorem derivative_126_7 : e126.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_7) (congrArg (Expr.smartMul e91) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_128_7 : e128.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_7) (congrArg (Expr.smartMul e127) derivative_126_7)).trans (by with_unfolding_all rfl)

theorem derivative_129_7 : e129.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_7 derivative_128_7).trans (by with_unfolding_all rfl)

theorem derivative_76_7 : e76.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_7 : e77.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_7) (congrArg (Expr.smartMul e16) derivative_76_7)).trans (by with_unfolding_all rfl)

theorem derivative_78_7 : e78.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_7) (congrArg (Expr.smartMul e77) derivative_14_7)).trans (by with_unfolding_all rfl)

theorem derivative_79_7 : e79.diff ⟨7, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_80_7 : e80.diff ⟨7, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_7) (congrArg (Expr.smartMul e79) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_81_7 : e81.diff ⟨7, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd derivative_78_7 derivative_80_7).trans (by with_unfolding_all rfl)

theorem derivative_85_7 : e85.diff ⟨7, by decide⟩ = e1027 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_7).trans (by with_unfolding_all rfl)

theorem derivative_82_7 : e82.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_7 : e83.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_7) (congrArg (Expr.smartMul e82) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_84_7 : e84.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_7).trans (by with_unfolding_all rfl)

theorem derivative_86_7 : e86.diff ⟨7, by decide⟩ = e1028 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_7) (congrArg (Expr.smartMul e85) derivative_84_7)).trans (by with_unfolding_all rfl)

theorem derivative_98_7 : e98.diff ⟨7, by decide⟩ = e1030 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_7) (congrArg (Expr.smartMul e86) derivative_86_7)).trans (by with_unfolding_all rfl)

theorem derivative_99_7 : e99.diff ⟨7, by decide⟩ = e1031 := (congrArg Expr.smartNeg derivative_98_7).trans (by with_unfolding_all rfl)

theorem derivative_100_7 : e100.diff ⟨7, by decide⟩ = e1031 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_99_7).trans (by with_unfolding_all rfl)

theorem derivative_101_7 : e101.diff ⟨7, by decide⟩ = e1032 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_7).trans (by with_unfolding_all rfl)

theorem derivative_112_7 : e112.diff ⟨7, by decide⟩ = e1033 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_7) (congrArg (Expr.smartMul e101) derivative_97_7)).trans (by with_unfolding_all rfl)

theorem derivative_113_7 : e113.diff ⟨7, by decide⟩ = e1034 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_7) (congrArg (Expr.smartMul e86) derivative_91_7)).trans (by with_unfolding_all rfl)

theorem derivative_114_7 : e114.diff ⟨7, by decide⟩ = e1035 := (congrArg Expr.smartNeg derivative_113_7).trans (by with_unfolding_all rfl)

theorem derivative_115_7 : e115.diff ⟨7, by decide⟩ = e1036 := (congrArg₂ Expr.smartAdd derivative_112_7 derivative_114_7).trans (by with_unfolding_all rfl)

theorem derivative_102_7 : e102.diff ⟨7, by decide⟩ = e1039 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_7) (congrArg (Expr.smartMul e101) derivative_91_7)).trans (by with_unfolding_all rfl)

theorem derivative_103_7 : e103.diff ⟨7, by decide⟩ = e1040 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_7) (congrArg (Expr.smartMul e86) derivative_97_7)).trans (by with_unfolding_all rfl)

theorem derivative_104_7 : e104.diff ⟨7, by decide⟩ = e1041 := (congrArg₂ Expr.smartAdd derivative_102_7 derivative_103_7).trans (by with_unfolding_all rfl)

theorem derivative_105_7 : e105.diff ⟨7, by decide⟩ = e1043 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_7) (congrArg (Expr.smartMul e104) derivative_104_7)).trans (by with_unfolding_all rfl)

theorem derivative_106_7 : e106.diff ⟨7, by decide⟩ = e1044 := (congrArg Expr.smartNeg derivative_105_7).trans (by with_unfolding_all rfl)

theorem derivative_107_7 : e107.diff ⟨7, by decide⟩ = e1044 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_106_7).trans (by with_unfolding_all rfl)

theorem derivative_108_7 : e108.diff ⟨7, by decide⟩ = e1045 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_7).trans (by with_unfolding_all rfl)

theorem derivative_109_7 : e109.diff ⟨7, by decide⟩ = e1047 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_7) (congrArg (Expr.smartMul e101) derivative_108_7)).trans (by with_unfolding_all rfl)

theorem derivative_110_7 : e110.diff ⟨7, by decide⟩ = e1050 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_7) (congrArg (Expr.smartMul e86) derivative_104_7)).trans (by with_unfolding_all rfl)

theorem derivative_111_7 : e111.diff ⟨7, by decide⟩ = e1051 := (congrArg₂ Expr.smartAdd derivative_109_7 derivative_110_7).trans (by with_unfolding_all rfl)

theorem derivative_123_7 : e123.diff ⟨7, by decide⟩ = e1053 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_7) (congrArg (Expr.smartMul e115) derivative_111_7)).trans (by with_unfolding_all rfl)

theorem derivative_124_7 : e124.diff ⟨7, by decide⟩ = e1054 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_7).trans (by with_unfolding_all rfl)

theorem derivative_122_7 : e122.diff ⟨7, by decide⟩ = e1056 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_7) (congrArg (Expr.smartMul e108) derivative_97_7)).trans (by with_unfolding_all rfl)

theorem derivative_125_7 : e125.diff ⟨7, by decide⟩ = e1058 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_7) (congrArg (Expr.smartMul e124) derivative_122_7)).trans (by with_unfolding_all rfl)

theorem derivative_130_7 : e130.diff ⟨7, by decide⟩ = e1059 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_7) (congrArg (Expr.smartMul e129) derivative_125_7)).trans (by with_unfolding_all rfl)

theorem derivative_120_7 : e120.diff ⟨7, by decide⟩ = e1060 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_7).trans (by with_unfolding_all rfl)

theorem derivative_116_7 : e116.diff ⟨7, by decide⟩ = e1064 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_7) (congrArg (Expr.smartMul e101) derivative_104_7)).trans (by with_unfolding_all rfl)

theorem derivative_117_7 : e117.diff ⟨7, by decide⟩ = e1067 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_7) (congrArg (Expr.smartMul e86) derivative_108_7)).trans (by with_unfolding_all rfl)

theorem derivative_118_7 : e118.diff ⟨7, by decide⟩ = e1068 := (congrArg Expr.smartNeg derivative_117_7).trans (by with_unfolding_all rfl)

theorem derivative_119_7 : e119.diff ⟨7, by decide⟩ = e1069 := (congrArg₂ Expr.smartAdd derivative_116_7 derivative_118_7).trans (by with_unfolding_all rfl)

theorem derivative_121_7 : e121.diff ⟨7, by decide⟩ = e1071 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_7) (congrArg (Expr.smartMul e120) derivative_119_7)).trans (by with_unfolding_all rfl)

theorem derivative_131_7 : e131.diff ⟨7, by decide⟩ = e1072 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_7) (congrArg (Expr.smartMul e121) derivative_73_7)).trans (by with_unfolding_all rfl)

theorem derivative_132_7 : e132.diff ⟨7, by decide⟩ = e1073 := (congrArg₂ Expr.smartAdd derivative_130_7 derivative_131_7).trans (by with_unfolding_all rfl)

theorem derivative_149_7 : e149.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_7 : e150.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_7) (congrArg (Expr.smartMul e149) derivative_149_7)).trans (by with_unfolding_all rfl)

theorem derivative_144_7 : e144.diff ⟨7, by decide⟩ = e1075 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_7) (congrArg (Expr.smartMul e121) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_145_7 : e145.diff ⟨7, by decide⟩ = e1075 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_144_7).trans (by with_unfolding_all rfl)

theorem derivative_146_7 : e146.diff ⟨7, by decide⟩ = e1076 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_7).trans (by with_unfolding_all rfl)

theorem derivative_147_7 : e147.diff ⟨7, by decide⟩ = e1077 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_7).trans (by with_unfolding_all rfl)

theorem derivative_148_7 : e148.diff ⟨7, by decide⟩ = e1080 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_7) (congrArg (Expr.smartMul e147) derivative_121_7)).trans (by with_unfolding_all rfl)

theorem derivative_151_7 : e151.diff ⟨7, by decide⟩ = e1082 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_7) (congrArg (Expr.smartMul e148) derivative_148_7)).trans (by with_unfolding_all rfl)

theorem derivative_152_7 : e152.diff ⟨7, by decide⟩ = e1083 := (congrArg Expr.smartNeg derivative_151_7).trans (by with_unfolding_all rfl)

theorem derivative_153_7 : e153.diff ⟨7, by decide⟩ = e1083 := (congrArg₂ Expr.smartAdd derivative_150_7 derivative_152_7).trans (by with_unfolding_all rfl)

theorem derivative_154_7 : e154.diff ⟨7, by decide⟩ = e1084 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_7).trans (by with_unfolding_all rfl)

theorem derivative_184_7 : e184.diff ⟨7, by decide⟩ = e1085 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_7).trans (by with_unfolding_all rfl)

theorem derivative_183_7 : e183.diff ⟨7, by decide⟩ = e1087 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_7) (congrArg (Expr.smartMul e148) derivative_67_7)).trans (by with_unfolding_all rfl)

theorem derivative_185_7 : e185.diff ⟨7, by decide⟩ = e1089 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_7) (congrArg (Expr.smartMul e184) derivative_183_7)).trans (by with_unfolding_all rfl)

theorem derivative_186_7 : e186.diff ⟨7, by decide⟩ = e1090 := (congrArg₂ Expr.smartAdd derivative_132_7 derivative_185_7).trans (by with_unfolding_all rfl)

theorem derivative_133_7 : e133.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_7 : e134.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_7) (congrArg (Expr.smartMul e16) derivative_133_7)).trans (by with_unfolding_all rfl)

theorem derivative_135_7 : e135.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_7) (congrArg (Expr.smartMul e134) derivative_14_7)).trans (by with_unfolding_all rfl)

theorem derivative_136_7 : e136.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_7 : e137.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_7) (congrArg (Expr.smartMul e136) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_138_7 : e138.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_7 derivative_137_7).trans (by with_unfolding_all rfl)

theorem derivative_142_7 : e142.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_7).trans (by with_unfolding_all rfl)

theorem derivative_139_7 : e139.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_7 : e140.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_7) (congrArg (Expr.smartMul e139) derivative_2_7)).trans (by with_unfolding_all rfl)

theorem derivative_141_7 : e141.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_7).trans (by with_unfolding_all rfl)

theorem derivative_143_7 : e143.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_7) (congrArg (Expr.smartMul e142) derivative_141_7)).trans (by with_unfolding_all rfl)

theorem derivative_155_7 : e155.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_7) (congrArg (Expr.smartMul e143) derivative_143_7)).trans (by with_unfolding_all rfl)

theorem derivative_156_7 : e156.diff ⟨7, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_7).trans (by with_unfolding_all rfl)

theorem derivative_157_7 : e157.diff ⟨7, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_156_7).trans (by with_unfolding_all rfl)

theorem derivative_158_7 : e158.diff ⟨7, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_7).trans (by with_unfolding_all rfl)

theorem derivative_169_7 : e169.diff ⟨7, by decide⟩ = e1092 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_7) (congrArg (Expr.smartMul e158) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_170_7 : e170.diff ⟨7, by decide⟩ = e1093 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_7) (congrArg (Expr.smartMul e143) derivative_148_7)).trans (by with_unfolding_all rfl)

theorem derivative_171_7 : e171.diff ⟨7, by decide⟩ = e1094 := (congrArg Expr.smartNeg derivative_170_7).trans (by with_unfolding_all rfl)

theorem derivative_172_7 : e172.diff ⟨7, by decide⟩ = e1095 := (congrArg₂ Expr.smartAdd derivative_169_7 derivative_171_7).trans (by with_unfolding_all rfl)

theorem derivative_159_7 : e159.diff ⟨7, by decide⟩ = e1097 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_7) (congrArg (Expr.smartMul e158) derivative_148_7)).trans (by with_unfolding_all rfl)

theorem derivative_160_7 : e160.diff ⟨7, by decide⟩ = e1098 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_7) (congrArg (Expr.smartMul e143) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_161_7 : e161.diff ⟨7, by decide⟩ = e1099 := (congrArg₂ Expr.smartAdd derivative_159_7 derivative_160_7).trans (by with_unfolding_all rfl)

theorem derivative_162_7 : e162.diff ⟨7, by decide⟩ = e1101 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_7) (congrArg (Expr.smartMul e161) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_163_7 : e163.diff ⟨7, by decide⟩ = e1102 := (congrArg Expr.smartNeg derivative_162_7).trans (by with_unfolding_all rfl)

theorem derivative_164_7 : e164.diff ⟨7, by decide⟩ = e1102 := (congrArg₂ Expr.smartAdd derivative_27_7 derivative_163_7).trans (by with_unfolding_all rfl)

theorem derivative_165_7 : e165.diff ⟨7, by decide⟩ = e1103 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_7).trans (by with_unfolding_all rfl)

theorem derivative_166_7 : e166.diff ⟨7, by decide⟩ = e1104 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_7) (congrArg (Expr.smartMul e158) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_167_7 : e167.diff ⟨7, by decide⟩ = e1105 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_7) (congrArg (Expr.smartMul e143) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_168_7 : e168.diff ⟨7, by decide⟩ = e1106 := (congrArg₂ Expr.smartAdd derivative_166_7 derivative_167_7).trans (by with_unfolding_all rfl)

theorem derivative_180_7 : e180.diff ⟨7, by decide⟩ = e1108 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_7) (congrArg (Expr.smartMul e172) derivative_168_7)).trans (by with_unfolding_all rfl)

theorem derivative_181_7 : e181.diff ⟨7, by decide⟩ = e1109 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_7).trans (by with_unfolding_all rfl)

theorem derivative_179_7 : e179.diff ⟨7, by decide⟩ = e1113 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_7) (congrArg (Expr.smartMul e165) derivative_154_7)).trans (by with_unfolding_all rfl)

theorem derivative_182_7 : e182.diff ⟨7, by decide⟩ = e1115 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_7) (congrArg (Expr.smartMul e181) derivative_179_7)).trans (by with_unfolding_all rfl)

theorem derivative_187_7 : e187.diff ⟨7, by decide⟩ = e1117 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_7) (congrArg (Expr.smartMul e186) derivative_182_7)).trans (by with_unfolding_all rfl)

theorem derivative_177_7 : e177.diff ⟨7, by decide⟩ = e1118 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_7).trans (by with_unfolding_all rfl)

theorem derivative_173_7 : e173.diff ⟨7, by decide⟩ = e1120 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_7) (congrArg (Expr.smartMul e158) derivative_161_7)).trans (by with_unfolding_all rfl)

theorem derivative_174_7 : e174.diff ⟨7, by decide⟩ = e1121 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_7) (congrArg (Expr.smartMul e143) derivative_165_7)).trans (by with_unfolding_all rfl)

theorem derivative_175_7 : e175.diff ⟨7, by decide⟩ = e1122 := (congrArg Expr.smartNeg derivative_174_7).trans (by with_unfolding_all rfl)

theorem derivative_176_7 : e176.diff ⟨7, by decide⟩ = e1123 := (congrArg₂ Expr.smartAdd derivative_173_7 derivative_175_7).trans (by with_unfolding_all rfl)

theorem derivative_178_7 : e178.diff ⟨7, by decide⟩ = e1125 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_7) (congrArg (Expr.smartMul e177) derivative_176_7)).trans (by with_unfolding_all rfl)

theorem derivative_188_7 : e188.diff ⟨7, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_7 : e189.diff ⟨7, by decide⟩ = e1126 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_7) (congrArg (Expr.smartMul e178) derivative_188_7)).trans (by with_unfolding_all rfl)

theorem derivative_190_7 : e190.diff ⟨7, by decide⟩ = e1127 := (congrArg₂ Expr.smartAdd derivative_187_7 derivative_189_7).trans (by with_unfolding_all rfl)

theorem derivative_9_8 : e9.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_8 : e3.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_8 : e1.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_8 : e0.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_8 : e2.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_8) (congrArg (Expr.smartMul e1) derivative_0_8)).trans (by with_unfolding_all rfl)

theorem derivative_4_8 : e4.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_8) (congrArg (Expr.smartMul e3) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_6_8 : e6.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_8).trans (by with_unfolding_all rfl)

theorem derivative_7_8 : e7.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_8).trans (by with_unfolding_all rfl)

theorem derivative_5_8 : e5.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_8).trans (by with_unfolding_all rfl)

theorem derivative_8_8 : e8.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_8) (congrArg (Expr.smartMul e7) derivative_5_8)).trans (by with_unfolding_all rfl)

theorem derivative_10_8 : e10.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_8 : e11.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_8) (congrArg (Expr.smartMul e8) derivative_10_8)).trans (by with_unfolding_all rfl)

theorem derivative_12_8 : e12.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_8 derivative_11_8).trans (by with_unfolding_all rfl)

theorem derivative_33_8 : e33.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_8 : e34.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_8) (congrArg (Expr.smartMul e33) derivative_33_8)).trans (by with_unfolding_all rfl)

theorem derivative_27_8 : e27.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_8 : e28.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_8) (congrArg (Expr.smartMul e8) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_29_8 : e29.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_28_8).trans (by with_unfolding_all rfl)

theorem derivative_30_8 : e30.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_8).trans (by with_unfolding_all rfl)

theorem derivative_31_8 : e31.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_8).trans (by with_unfolding_all rfl)

theorem derivative_32_8 : e32.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_8) (congrArg (Expr.smartMul e31) derivative_8_8)).trans (by with_unfolding_all rfl)

theorem derivative_35_8 : e35.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_8) (congrArg (Expr.smartMul e32) derivative_32_8)).trans (by with_unfolding_all rfl)

theorem derivative_36_8 : e36.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_8).trans (by with_unfolding_all rfl)

theorem derivative_37_8 : e37.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_8 derivative_36_8).trans (by with_unfolding_all rfl)

theorem derivative_38_8 : e38.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_8).trans (by with_unfolding_all rfl)

theorem derivative_69_8 : e69.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_8).trans (by with_unfolding_all rfl)

theorem derivative_67_8 : e67.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_8 : e68.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_8) (congrArg (Expr.smartMul e32) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_70_8 : e70.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_8) (congrArg (Expr.smartMul e69) derivative_68_8)).trans (by with_unfolding_all rfl)

theorem derivative_71_8 : e71.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_8 derivative_70_8).trans (by with_unfolding_all rfl)

theorem derivative_16_8 : e16.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_8 : e15.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_8 : e17.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_8) (congrArg (Expr.smartMul e16) derivative_15_8)).trans (by with_unfolding_all rfl)

theorem derivative_13_8 : e13.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_8 : e14.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_8) (congrArg (Expr.smartMul e0) derivative_13_8)).trans (by with_unfolding_all rfl)

theorem derivative_18_8 : e18.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_8) (congrArg (Expr.smartMul e17) derivative_14_8)).trans (by with_unfolding_all rfl)

theorem derivative_19_8 : e19.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_8 : e20.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_8) (congrArg (Expr.smartMul e19) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_21_8 : e21.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_8 derivative_20_8).trans (by with_unfolding_all rfl)

theorem derivative_25_8 : e25.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_8).trans (by with_unfolding_all rfl)

theorem derivative_22_8 : e22.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_8 : e23.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_8) (congrArg (Expr.smartMul e22) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_24_8 : e24.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_8).trans (by with_unfolding_all rfl)

theorem derivative_26_8 : e26.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_8) (congrArg (Expr.smartMul e25) derivative_24_8)).trans (by with_unfolding_all rfl)

theorem derivative_39_8 : e39.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_8) (congrArg (Expr.smartMul e26) derivative_26_8)).trans (by with_unfolding_all rfl)

theorem derivative_40_8 : e40.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_8).trans (by with_unfolding_all rfl)

theorem derivative_41_8 : e41.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_40_8).trans (by with_unfolding_all rfl)

theorem derivative_42_8 : e42.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_8).trans (by with_unfolding_all rfl)

theorem derivative_53_8 : e53.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_8) (congrArg (Expr.smartMul e42) derivative_38_8)).trans (by with_unfolding_all rfl)

theorem derivative_54_8 : e54.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_8) (congrArg (Expr.smartMul e26) derivative_32_8)).trans (by with_unfolding_all rfl)

theorem derivative_55_8 : e55.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_8).trans (by with_unfolding_all rfl)

theorem derivative_56_8 : e56.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_8 derivative_55_8).trans (by with_unfolding_all rfl)

theorem derivative_43_8 : e43.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_8) (congrArg (Expr.smartMul e42) derivative_32_8)).trans (by with_unfolding_all rfl)

theorem derivative_44_8 : e44.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_8) (congrArg (Expr.smartMul e26) derivative_38_8)).trans (by with_unfolding_all rfl)

theorem derivative_45_8 : e45.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_8 derivative_44_8).trans (by with_unfolding_all rfl)

theorem derivative_46_8 : e46.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_8) (congrArg (Expr.smartMul e45) derivative_45_8)).trans (by with_unfolding_all rfl)

theorem derivative_47_8 : e47.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_8).trans (by with_unfolding_all rfl)

theorem derivative_48_8 : e48.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_47_8).trans (by with_unfolding_all rfl)

theorem derivative_49_8 : e49.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_8).trans (by with_unfolding_all rfl)

theorem derivative_50_8 : e50.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_8) (congrArg (Expr.smartMul e42) derivative_49_8)).trans (by with_unfolding_all rfl)

theorem derivative_51_8 : e51.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_8) (congrArg (Expr.smartMul e26) derivative_45_8)).trans (by with_unfolding_all rfl)

theorem derivative_52_8 : e52.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_8 derivative_51_8).trans (by with_unfolding_all rfl)

theorem derivative_64_8 : e64.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_8) (congrArg (Expr.smartMul e56) derivative_52_8)).trans (by with_unfolding_all rfl)

theorem derivative_65_8 : e65.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_8).trans (by with_unfolding_all rfl)

theorem derivative_63_8 : e63.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_8) (congrArg (Expr.smartMul e49) derivative_38_8)).trans (by with_unfolding_all rfl)

theorem derivative_66_8 : e66.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_8) (congrArg (Expr.smartMul e65) derivative_63_8)).trans (by with_unfolding_all rfl)

theorem derivative_72_8 : e72.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_8) (congrArg (Expr.smartMul e71) derivative_66_8)).trans (by with_unfolding_all rfl)

theorem derivative_61_8 : e61.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_8).trans (by with_unfolding_all rfl)

theorem derivative_57_8 : e57.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_8) (congrArg (Expr.smartMul e42) derivative_45_8)).trans (by with_unfolding_all rfl)

theorem derivative_58_8 : e58.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_8) (congrArg (Expr.smartMul e26) derivative_49_8)).trans (by with_unfolding_all rfl)

theorem derivative_59_8 : e59.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_8).trans (by with_unfolding_all rfl)

theorem derivative_60_8 : e60.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_8 derivative_59_8).trans (by with_unfolding_all rfl)

theorem derivative_62_8 : e62.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_8) (congrArg (Expr.smartMul e61) derivative_60_8)).trans (by with_unfolding_all rfl)

theorem derivative_73_8 : e73.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_8 : e74.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_8) (congrArg (Expr.smartMul e62) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_75_8 : e75.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_8 derivative_74_8).trans (by with_unfolding_all rfl)

theorem derivative_92_8 : e92.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_8 : e93.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_8) (congrArg (Expr.smartMul e92) derivative_92_8)).trans (by with_unfolding_all rfl)

theorem derivative_87_8 : e87.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_8) (congrArg (Expr.smartMul e62) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_88_8 : e88.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_87_8).trans (by with_unfolding_all rfl)

theorem derivative_89_8 : e89.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_8).trans (by with_unfolding_all rfl)

theorem derivative_90_8 : e90.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_8).trans (by with_unfolding_all rfl)

theorem derivative_91_8 : e91.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_8) (congrArg (Expr.smartMul e90) derivative_62_8)).trans (by with_unfolding_all rfl)

theorem derivative_94_8 : e94.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_8) (congrArg (Expr.smartMul e91) derivative_91_8)).trans (by with_unfolding_all rfl)

theorem derivative_95_8 : e95.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_8).trans (by with_unfolding_all rfl)

theorem derivative_96_8 : e96.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_8 derivative_95_8).trans (by with_unfolding_all rfl)

theorem derivative_97_8 : e97.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_8).trans (by with_unfolding_all rfl)

theorem derivative_127_8 : e127.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_8).trans (by with_unfolding_all rfl)

theorem derivative_126_8 : e126.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_8) (congrArg (Expr.smartMul e91) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_128_8 : e128.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_8) (congrArg (Expr.smartMul e127) derivative_126_8)).trans (by with_unfolding_all rfl)

theorem derivative_129_8 : e129.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_8 derivative_128_8).trans (by with_unfolding_all rfl)

theorem derivative_76_8 : e76.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_8 : e77.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_8) (congrArg (Expr.smartMul e16) derivative_76_8)).trans (by with_unfolding_all rfl)

theorem derivative_78_8 : e78.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_8) (congrArg (Expr.smartMul e77) derivative_14_8)).trans (by with_unfolding_all rfl)

theorem derivative_79_8 : e79.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_8 : e80.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_8) (congrArg (Expr.smartMul e79) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_81_8 : e81.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_8 derivative_80_8).trans (by with_unfolding_all rfl)

theorem derivative_85_8 : e85.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_8).trans (by with_unfolding_all rfl)

theorem derivative_82_8 : e82.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_8 : e83.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_8) (congrArg (Expr.smartMul e82) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_84_8 : e84.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_8).trans (by with_unfolding_all rfl)

theorem derivative_86_8 : e86.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_8) (congrArg (Expr.smartMul e85) derivative_84_8)).trans (by with_unfolding_all rfl)

theorem derivative_98_8 : e98.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_8) (congrArg (Expr.smartMul e86) derivative_86_8)).trans (by with_unfolding_all rfl)

theorem derivative_99_8 : e99.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_8).trans (by with_unfolding_all rfl)

theorem derivative_100_8 : e100.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_99_8).trans (by with_unfolding_all rfl)

theorem derivative_101_8 : e101.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_8).trans (by with_unfolding_all rfl)

theorem derivative_112_8 : e112.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_8) (congrArg (Expr.smartMul e101) derivative_97_8)).trans (by with_unfolding_all rfl)

theorem derivative_113_8 : e113.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_8) (congrArg (Expr.smartMul e86) derivative_91_8)).trans (by with_unfolding_all rfl)

theorem derivative_114_8 : e114.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_8).trans (by with_unfolding_all rfl)

theorem derivative_115_8 : e115.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_8 derivative_114_8).trans (by with_unfolding_all rfl)

theorem derivative_102_8 : e102.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_8) (congrArg (Expr.smartMul e101) derivative_91_8)).trans (by with_unfolding_all rfl)

theorem derivative_103_8 : e103.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_8) (congrArg (Expr.smartMul e86) derivative_97_8)).trans (by with_unfolding_all rfl)

theorem derivative_104_8 : e104.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_8 derivative_103_8).trans (by with_unfolding_all rfl)

theorem derivative_105_8 : e105.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_8) (congrArg (Expr.smartMul e104) derivative_104_8)).trans (by with_unfolding_all rfl)

theorem derivative_106_8 : e106.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_8).trans (by with_unfolding_all rfl)

theorem derivative_107_8 : e107.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_106_8).trans (by with_unfolding_all rfl)

theorem derivative_108_8 : e108.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_8).trans (by with_unfolding_all rfl)

theorem derivative_109_8 : e109.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_8) (congrArg (Expr.smartMul e101) derivative_108_8)).trans (by with_unfolding_all rfl)

theorem derivative_110_8 : e110.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_8) (congrArg (Expr.smartMul e86) derivative_104_8)).trans (by with_unfolding_all rfl)

theorem derivative_111_8 : e111.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_8 derivative_110_8).trans (by with_unfolding_all rfl)

theorem derivative_123_8 : e123.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_8) (congrArg (Expr.smartMul e115) derivative_111_8)).trans (by with_unfolding_all rfl)

theorem derivative_124_8 : e124.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_8).trans (by with_unfolding_all rfl)

theorem derivative_122_8 : e122.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_8) (congrArg (Expr.smartMul e108) derivative_97_8)).trans (by with_unfolding_all rfl)

theorem derivative_125_8 : e125.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_8) (congrArg (Expr.smartMul e124) derivative_122_8)).trans (by with_unfolding_all rfl)

theorem derivative_130_8 : e130.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_8) (congrArg (Expr.smartMul e129) derivative_125_8)).trans (by with_unfolding_all rfl)

theorem derivative_120_8 : e120.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_8).trans (by with_unfolding_all rfl)

theorem derivative_116_8 : e116.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_8) (congrArg (Expr.smartMul e101) derivative_104_8)).trans (by with_unfolding_all rfl)

theorem derivative_117_8 : e117.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_8) (congrArg (Expr.smartMul e86) derivative_108_8)).trans (by with_unfolding_all rfl)

theorem derivative_118_8 : e118.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_8).trans (by with_unfolding_all rfl)

theorem derivative_119_8 : e119.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_8 derivative_118_8).trans (by with_unfolding_all rfl)

theorem derivative_121_8 : e121.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_8) (congrArg (Expr.smartMul e120) derivative_119_8)).trans (by with_unfolding_all rfl)

theorem derivative_131_8 : e131.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_8) (congrArg (Expr.smartMul e121) derivative_73_8)).trans (by with_unfolding_all rfl)

theorem derivative_132_8 : e132.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_130_8 derivative_131_8).trans (by with_unfolding_all rfl)

theorem derivative_149_8 : e149.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_8 : e150.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_8) (congrArg (Expr.smartMul e149) derivative_149_8)).trans (by with_unfolding_all rfl)

theorem derivative_144_8 : e144.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_8) (congrArg (Expr.smartMul e121) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_145_8 : e145.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_144_8).trans (by with_unfolding_all rfl)

theorem derivative_146_8 : e146.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_8).trans (by with_unfolding_all rfl)

theorem derivative_147_8 : e147.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_8).trans (by with_unfolding_all rfl)

theorem derivative_148_8 : e148.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_8) (congrArg (Expr.smartMul e147) derivative_121_8)).trans (by with_unfolding_all rfl)

theorem derivative_151_8 : e151.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_8) (congrArg (Expr.smartMul e148) derivative_148_8)).trans (by with_unfolding_all rfl)

theorem derivative_152_8 : e152.diff ⟨8, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_8).trans (by with_unfolding_all rfl)

theorem derivative_153_8 : e153.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_8 derivative_152_8).trans (by with_unfolding_all rfl)

theorem derivative_154_8 : e154.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_8).trans (by with_unfolding_all rfl)

theorem derivative_184_8 : e184.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_8).trans (by with_unfolding_all rfl)

theorem derivative_183_8 : e183.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_8) (congrArg (Expr.smartMul e148) derivative_67_8)).trans (by with_unfolding_all rfl)

theorem derivative_185_8 : e185.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_8) (congrArg (Expr.smartMul e184) derivative_183_8)).trans (by with_unfolding_all rfl)

theorem derivative_186_8 : e186.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_132_8 derivative_185_8).trans (by with_unfolding_all rfl)

theorem derivative_133_8 : e133.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_8 : e134.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_8) (congrArg (Expr.smartMul e16) derivative_133_8)).trans (by with_unfolding_all rfl)

theorem derivative_135_8 : e135.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_8) (congrArg (Expr.smartMul e134) derivative_14_8)).trans (by with_unfolding_all rfl)

theorem derivative_136_8 : e136.diff ⟨8, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_137_8 : e137.diff ⟨8, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_8) (congrArg (Expr.smartMul e136) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_138_8 : e138.diff ⟨8, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd derivative_135_8 derivative_137_8).trans (by with_unfolding_all rfl)

theorem derivative_142_8 : e142.diff ⟨8, by decide⟩ = e1128 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_8).trans (by with_unfolding_all rfl)

theorem derivative_139_8 : e139.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_8 : e140.diff ⟨8, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_8) (congrArg (Expr.smartMul e139) derivative_2_8)).trans (by with_unfolding_all rfl)

theorem derivative_141_8 : e141.diff ⟨8, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_8).trans (by with_unfolding_all rfl)

theorem derivative_143_8 : e143.diff ⟨8, by decide⟩ = e1129 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_8) (congrArg (Expr.smartMul e142) derivative_141_8)).trans (by with_unfolding_all rfl)

theorem derivative_155_8 : e155.diff ⟨8, by decide⟩ = e1131 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_8) (congrArg (Expr.smartMul e143) derivative_143_8)).trans (by with_unfolding_all rfl)

theorem derivative_156_8 : e156.diff ⟨8, by decide⟩ = e1132 := (congrArg Expr.smartNeg derivative_155_8).trans (by with_unfolding_all rfl)

theorem derivative_157_8 : e157.diff ⟨8, by decide⟩ = e1132 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_156_8).trans (by with_unfolding_all rfl)

theorem derivative_158_8 : e158.diff ⟨8, by decide⟩ = e1133 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_8).trans (by with_unfolding_all rfl)

theorem derivative_169_8 : e169.diff ⟨8, by decide⟩ = e1134 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_8) (congrArg (Expr.smartMul e158) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_170_8 : e170.diff ⟨8, by decide⟩ = e1135 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_8) (congrArg (Expr.smartMul e143) derivative_148_8)).trans (by with_unfolding_all rfl)

theorem derivative_171_8 : e171.diff ⟨8, by decide⟩ = e1136 := (congrArg Expr.smartNeg derivative_170_8).trans (by with_unfolding_all rfl)

theorem derivative_172_8 : e172.diff ⟨8, by decide⟩ = e1137 := (congrArg₂ Expr.smartAdd derivative_169_8 derivative_171_8).trans (by with_unfolding_all rfl)

theorem derivative_159_8 : e159.diff ⟨8, by decide⟩ = e1140 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_8) (congrArg (Expr.smartMul e158) derivative_148_8)).trans (by with_unfolding_all rfl)

theorem derivative_160_8 : e160.diff ⟨8, by decide⟩ = e1141 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_8) (congrArg (Expr.smartMul e143) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_161_8 : e161.diff ⟨8, by decide⟩ = e1142 := (congrArg₂ Expr.smartAdd derivative_159_8 derivative_160_8).trans (by with_unfolding_all rfl)

theorem derivative_162_8 : e162.diff ⟨8, by decide⟩ = e1144 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_8) (congrArg (Expr.smartMul e161) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_163_8 : e163.diff ⟨8, by decide⟩ = e1145 := (congrArg Expr.smartNeg derivative_162_8).trans (by with_unfolding_all rfl)

theorem derivative_164_8 : e164.diff ⟨8, by decide⟩ = e1145 := (congrArg₂ Expr.smartAdd derivative_27_8 derivative_163_8).trans (by with_unfolding_all rfl)

theorem derivative_165_8 : e165.diff ⟨8, by decide⟩ = e1146 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_8).trans (by with_unfolding_all rfl)

theorem derivative_166_8 : e166.diff ⟨8, by decide⟩ = e1148 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_8) (congrArg (Expr.smartMul e158) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_167_8 : e167.diff ⟨8, by decide⟩ = e1151 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_8) (congrArg (Expr.smartMul e143) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_168_8 : e168.diff ⟨8, by decide⟩ = e1152 := (congrArg₂ Expr.smartAdd derivative_166_8 derivative_167_8).trans (by with_unfolding_all rfl)

theorem derivative_180_8 : e180.diff ⟨8, by decide⟩ = e1154 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_8) (congrArg (Expr.smartMul e172) derivative_168_8)).trans (by with_unfolding_all rfl)

theorem derivative_181_8 : e181.diff ⟨8, by decide⟩ = e1155 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_8).trans (by with_unfolding_all rfl)

theorem derivative_179_8 : e179.diff ⟨8, by decide⟩ = e1157 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_8) (congrArg (Expr.smartMul e165) derivative_154_8)).trans (by with_unfolding_all rfl)

theorem derivative_182_8 : e182.diff ⟨8, by decide⟩ = e1159 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_8) (congrArg (Expr.smartMul e181) derivative_179_8)).trans (by with_unfolding_all rfl)

theorem derivative_187_8 : e187.diff ⟨8, by decide⟩ = e1160 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_8) (congrArg (Expr.smartMul e186) derivative_182_8)).trans (by with_unfolding_all rfl)

theorem derivative_177_8 : e177.diff ⟨8, by decide⟩ = e1161 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_8).trans (by with_unfolding_all rfl)

theorem derivative_173_8 : e173.diff ⟨8, by decide⟩ = e1165 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_8) (congrArg (Expr.smartMul e158) derivative_161_8)).trans (by with_unfolding_all rfl)

theorem derivative_174_8 : e174.diff ⟨8, by decide⟩ = e1168 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_8) (congrArg (Expr.smartMul e143) derivative_165_8)).trans (by with_unfolding_all rfl)

theorem derivative_175_8 : e175.diff ⟨8, by decide⟩ = e1169 := (congrArg Expr.smartNeg derivative_174_8).trans (by with_unfolding_all rfl)

theorem derivative_176_8 : e176.diff ⟨8, by decide⟩ = e1170 := (congrArg₂ Expr.smartAdd derivative_173_8 derivative_175_8).trans (by with_unfolding_all rfl)

theorem derivative_178_8 : e178.diff ⟨8, by decide⟩ = e1172 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_8) (congrArg (Expr.smartMul e177) derivative_176_8)).trans (by with_unfolding_all rfl)

theorem derivative_188_8 : e188.diff ⟨8, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_8 : e189.diff ⟨8, by decide⟩ = e1173 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_8) (congrArg (Expr.smartMul e178) derivative_188_8)).trans (by with_unfolding_all rfl)

theorem derivative_190_8 : e190.diff ⟨8, by decide⟩ = e1174 := (congrArg₂ Expr.smartAdd derivative_187_8 derivative_189_8).trans (by with_unfolding_all rfl)

theorem derivative_9_9 : e9.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_9 : e3.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_9 : e1.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_9 : e0.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_9 : e2.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_9) (congrArg (Expr.smartMul e1) derivative_0_9)).trans (by with_unfolding_all rfl)

theorem derivative_4_9 : e4.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_9) (congrArg (Expr.smartMul e3) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_6_9 : e6.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_9).trans (by with_unfolding_all rfl)

theorem derivative_7_9 : e7.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_9).trans (by with_unfolding_all rfl)

theorem derivative_5_9 : e5.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_9).trans (by with_unfolding_all rfl)

theorem derivative_8_9 : e8.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_9) (congrArg (Expr.smartMul e7) derivative_5_9)).trans (by with_unfolding_all rfl)

theorem derivative_10_9 : e10.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_9 : e11.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_9) (congrArg (Expr.smartMul e8) derivative_10_9)).trans (by with_unfolding_all rfl)

theorem derivative_12_9 : e12.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_9 derivative_11_9).trans (by with_unfolding_all rfl)

theorem derivative_33_9 : e33.diff ⟨9, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_34_9 : e34.diff ⟨9, by decide⟩ = e1175 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_9) (congrArg (Expr.smartMul e33) derivative_33_9)).trans (by with_unfolding_all rfl)

theorem derivative_27_9 : e27.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_9 : e28.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_9) (congrArg (Expr.smartMul e8) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_29_9 : e29.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_28_9).trans (by with_unfolding_all rfl)

theorem derivative_30_9 : e30.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_9).trans (by with_unfolding_all rfl)

theorem derivative_31_9 : e31.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_9).trans (by with_unfolding_all rfl)

theorem derivative_32_9 : e32.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_9) (congrArg (Expr.smartMul e31) derivative_8_9)).trans (by with_unfolding_all rfl)

theorem derivative_35_9 : e35.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_9) (congrArg (Expr.smartMul e32) derivative_32_9)).trans (by with_unfolding_all rfl)

theorem derivative_36_9 : e36.diff ⟨9, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_9).trans (by with_unfolding_all rfl)

theorem derivative_37_9 : e37.diff ⟨9, by decide⟩ = e1175 := (congrArg₂ Expr.smartAdd derivative_34_9 derivative_36_9).trans (by with_unfolding_all rfl)

theorem derivative_38_9 : e38.diff ⟨9, by decide⟩ = e1176 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_9).trans (by with_unfolding_all rfl)

theorem derivative_69_9 : e69.diff ⟨9, by decide⟩ = e1177 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_9).trans (by with_unfolding_all rfl)

theorem derivative_67_9 : e67.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_9 : e68.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_9) (congrArg (Expr.smartMul e32) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_70_9 : e70.diff ⟨9, by decide⟩ = e1178 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_9) (congrArg (Expr.smartMul e69) derivative_68_9)).trans (by with_unfolding_all rfl)

theorem derivative_71_9 : e71.diff ⟨9, by decide⟩ = e1178 := (congrArg₂ Expr.smartAdd derivative_12_9 derivative_70_9).trans (by with_unfolding_all rfl)

theorem derivative_16_9 : e16.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_9 : e15.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_9 : e17.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_9) (congrArg (Expr.smartMul e16) derivative_15_9)).trans (by with_unfolding_all rfl)

theorem derivative_13_9 : e13.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_9 : e14.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_9) (congrArg (Expr.smartMul e0) derivative_13_9)).trans (by with_unfolding_all rfl)

theorem derivative_18_9 : e18.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_9) (congrArg (Expr.smartMul e17) derivative_14_9)).trans (by with_unfolding_all rfl)

theorem derivative_19_9 : e19.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_9 : e20.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_9) (congrArg (Expr.smartMul e19) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_21_9 : e21.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_9 derivative_20_9).trans (by with_unfolding_all rfl)

theorem derivative_25_9 : e25.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_9).trans (by with_unfolding_all rfl)

theorem derivative_22_9 : e22.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_9 : e23.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_9) (congrArg (Expr.smartMul e22) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_24_9 : e24.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_9).trans (by with_unfolding_all rfl)

theorem derivative_26_9 : e26.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_9) (congrArg (Expr.smartMul e25) derivative_24_9)).trans (by with_unfolding_all rfl)

theorem derivative_39_9 : e39.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_9) (congrArg (Expr.smartMul e26) derivative_26_9)).trans (by with_unfolding_all rfl)

theorem derivative_40_9 : e40.diff ⟨9, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_9).trans (by with_unfolding_all rfl)

theorem derivative_41_9 : e41.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_40_9).trans (by with_unfolding_all rfl)

theorem derivative_42_9 : e42.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_9).trans (by with_unfolding_all rfl)

theorem derivative_53_9 : e53.diff ⟨9, by decide⟩ = e1180 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_9) (congrArg (Expr.smartMul e42) derivative_38_9)).trans (by with_unfolding_all rfl)

theorem derivative_54_9 : e54.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_9) (congrArg (Expr.smartMul e26) derivative_32_9)).trans (by with_unfolding_all rfl)

theorem derivative_55_9 : e55.diff ⟨9, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_9).trans (by with_unfolding_all rfl)

theorem derivative_56_9 : e56.diff ⟨9, by decide⟩ = e1180 := (congrArg₂ Expr.smartAdd derivative_53_9 derivative_55_9).trans (by with_unfolding_all rfl)

theorem derivative_43_9 : e43.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_9) (congrArg (Expr.smartMul e42) derivative_32_9)).trans (by with_unfolding_all rfl)

theorem derivative_44_9 : e44.diff ⟨9, by decide⟩ = e1182 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_9) (congrArg (Expr.smartMul e26) derivative_38_9)).trans (by with_unfolding_all rfl)

theorem derivative_45_9 : e45.diff ⟨9, by decide⟩ = e1182 := (congrArg₂ Expr.smartAdd derivative_43_9 derivative_44_9).trans (by with_unfolding_all rfl)

theorem derivative_46_9 : e46.diff ⟨9, by decide⟩ = e1184 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_9) (congrArg (Expr.smartMul e45) derivative_45_9)).trans (by with_unfolding_all rfl)

theorem derivative_47_9 : e47.diff ⟨9, by decide⟩ = e1185 := (congrArg Expr.smartNeg derivative_46_9).trans (by with_unfolding_all rfl)

theorem derivative_48_9 : e48.diff ⟨9, by decide⟩ = e1185 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_47_9).trans (by with_unfolding_all rfl)

theorem derivative_49_9 : e49.diff ⟨9, by decide⟩ = e1186 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_9).trans (by with_unfolding_all rfl)

theorem derivative_50_9 : e50.diff ⟨9, by decide⟩ = e1187 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_9) (congrArg (Expr.smartMul e42) derivative_49_9)).trans (by with_unfolding_all rfl)

theorem derivative_51_9 : e51.diff ⟨9, by decide⟩ = e1188 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_9) (congrArg (Expr.smartMul e26) derivative_45_9)).trans (by with_unfolding_all rfl)

theorem derivative_52_9 : e52.diff ⟨9, by decide⟩ = e1189 := (congrArg₂ Expr.smartAdd derivative_50_9 derivative_51_9).trans (by with_unfolding_all rfl)

theorem derivative_64_9 : e64.diff ⟨9, by decide⟩ = e1191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_9) (congrArg (Expr.smartMul e56) derivative_52_9)).trans (by with_unfolding_all rfl)

theorem derivative_65_9 : e65.diff ⟨9, by decide⟩ = e1192 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_9).trans (by with_unfolding_all rfl)

theorem derivative_63_9 : e63.diff ⟨9, by decide⟩ = e1196 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_9) (congrArg (Expr.smartMul e49) derivative_38_9)).trans (by with_unfolding_all rfl)

theorem derivative_66_9 : e66.diff ⟨9, by decide⟩ = e1198 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_9) (congrArg (Expr.smartMul e65) derivative_63_9)).trans (by with_unfolding_all rfl)

theorem derivative_72_9 : e72.diff ⟨9, by decide⟩ = e1200 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_9) (congrArg (Expr.smartMul e71) derivative_66_9)).trans (by with_unfolding_all rfl)

theorem derivative_61_9 : e61.diff ⟨9, by decide⟩ = e1201 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_9).trans (by with_unfolding_all rfl)

theorem derivative_57_9 : e57.diff ⟨9, by decide⟩ = e1203 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_9) (congrArg (Expr.smartMul e42) derivative_45_9)).trans (by with_unfolding_all rfl)

theorem derivative_58_9 : e58.diff ⟨9, by decide⟩ = e1204 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_9) (congrArg (Expr.smartMul e26) derivative_49_9)).trans (by with_unfolding_all rfl)

theorem derivative_59_9 : e59.diff ⟨9, by decide⟩ = e1205 := (congrArg Expr.smartNeg derivative_58_9).trans (by with_unfolding_all rfl)

theorem derivative_60_9 : e60.diff ⟨9, by decide⟩ = e1206 := (congrArg₂ Expr.smartAdd derivative_57_9 derivative_59_9).trans (by with_unfolding_all rfl)

theorem derivative_62_9 : e62.diff ⟨9, by decide⟩ = e1208 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_9) (congrArg (Expr.smartMul e61) derivative_60_9)).trans (by with_unfolding_all rfl)

theorem derivative_73_9 : e73.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_9 : e74.diff ⟨9, by decide⟩ = e1209 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_9) (congrArg (Expr.smartMul e62) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_75_9 : e75.diff ⟨9, by decide⟩ = e1210 := (congrArg₂ Expr.smartAdd derivative_72_9 derivative_74_9).trans (by with_unfolding_all rfl)

theorem derivative_92_9 : e92.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_9 : e93.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_9) (congrArg (Expr.smartMul e92) derivative_92_9)).trans (by with_unfolding_all rfl)

theorem derivative_87_9 : e87.diff ⟨9, by decide⟩ = e1212 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_9) (congrArg (Expr.smartMul e62) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_88_9 : e88.diff ⟨9, by decide⟩ = e1212 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_87_9).trans (by with_unfolding_all rfl)

theorem derivative_89_9 : e89.diff ⟨9, by decide⟩ = e1213 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_9).trans (by with_unfolding_all rfl)

theorem derivative_90_9 : e90.diff ⟨9, by decide⟩ = e1214 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_9).trans (by with_unfolding_all rfl)

theorem derivative_91_9 : e91.diff ⟨9, by decide⟩ = e1217 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_9) (congrArg (Expr.smartMul e90) derivative_62_9)).trans (by with_unfolding_all rfl)

theorem derivative_94_9 : e94.diff ⟨9, by decide⟩ = e1219 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_9) (congrArg (Expr.smartMul e91) derivative_91_9)).trans (by with_unfolding_all rfl)

theorem derivative_95_9 : e95.diff ⟨9, by decide⟩ = e1220 := (congrArg Expr.smartNeg derivative_94_9).trans (by with_unfolding_all rfl)

theorem derivative_96_9 : e96.diff ⟨9, by decide⟩ = e1220 := (congrArg₂ Expr.smartAdd derivative_93_9 derivative_95_9).trans (by with_unfolding_all rfl)

theorem derivative_97_9 : e97.diff ⟨9, by decide⟩ = e1221 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_9).trans (by with_unfolding_all rfl)

theorem derivative_127_9 : e127.diff ⟨9, by decide⟩ = e1222 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_9).trans (by with_unfolding_all rfl)

theorem derivative_126_9 : e126.diff ⟨9, by decide⟩ = e1224 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_9) (congrArg (Expr.smartMul e91) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_128_9 : e128.diff ⟨9, by decide⟩ = e1226 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_9) (congrArg (Expr.smartMul e127) derivative_126_9)).trans (by with_unfolding_all rfl)

theorem derivative_129_9 : e129.diff ⟨9, by decide⟩ = e1227 := (congrArg₂ Expr.smartAdd derivative_75_9 derivative_128_9).trans (by with_unfolding_all rfl)

theorem derivative_76_9 : e76.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_9 : e77.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_9) (congrArg (Expr.smartMul e16) derivative_76_9)).trans (by with_unfolding_all rfl)

theorem derivative_78_9 : e78.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_9) (congrArg (Expr.smartMul e77) derivative_14_9)).trans (by with_unfolding_all rfl)

theorem derivative_79_9 : e79.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_9 : e80.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_9) (congrArg (Expr.smartMul e79) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_81_9 : e81.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_9 derivative_80_9).trans (by with_unfolding_all rfl)

theorem derivative_85_9 : e85.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_9).trans (by with_unfolding_all rfl)

theorem derivative_82_9 : e82.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_9 : e83.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_9) (congrArg (Expr.smartMul e82) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_84_9 : e84.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_9).trans (by with_unfolding_all rfl)

theorem derivative_86_9 : e86.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_9) (congrArg (Expr.smartMul e85) derivative_84_9)).trans (by with_unfolding_all rfl)

theorem derivative_98_9 : e98.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_9) (congrArg (Expr.smartMul e86) derivative_86_9)).trans (by with_unfolding_all rfl)

theorem derivative_99_9 : e99.diff ⟨9, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_9).trans (by with_unfolding_all rfl)

theorem derivative_100_9 : e100.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_99_9).trans (by with_unfolding_all rfl)

theorem derivative_101_9 : e101.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_9).trans (by with_unfolding_all rfl)

theorem derivative_112_9 : e112.diff ⟨9, by decide⟩ = e1229 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_9) (congrArg (Expr.smartMul e101) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_113_9 : e113.diff ⟨9, by decide⟩ = e1230 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_9) (congrArg (Expr.smartMul e86) derivative_91_9)).trans (by with_unfolding_all rfl)

theorem derivative_114_9 : e114.diff ⟨9, by decide⟩ = e1231 := (congrArg Expr.smartNeg derivative_113_9).trans (by with_unfolding_all rfl)

theorem derivative_115_9 : e115.diff ⟨9, by decide⟩ = e1232 := (congrArg₂ Expr.smartAdd derivative_112_9 derivative_114_9).trans (by with_unfolding_all rfl)

theorem derivative_102_9 : e102.diff ⟨9, by decide⟩ = e1234 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_9) (congrArg (Expr.smartMul e101) derivative_91_9)).trans (by with_unfolding_all rfl)

theorem derivative_103_9 : e103.diff ⟨9, by decide⟩ = e1235 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_9) (congrArg (Expr.smartMul e86) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_104_9 : e104.diff ⟨9, by decide⟩ = e1236 := (congrArg₂ Expr.smartAdd derivative_102_9 derivative_103_9).trans (by with_unfolding_all rfl)

theorem derivative_105_9 : e105.diff ⟨9, by decide⟩ = e1238 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_9) (congrArg (Expr.smartMul e104) derivative_104_9)).trans (by with_unfolding_all rfl)

theorem derivative_106_9 : e106.diff ⟨9, by decide⟩ = e1239 := (congrArg Expr.smartNeg derivative_105_9).trans (by with_unfolding_all rfl)

theorem derivative_107_9 : e107.diff ⟨9, by decide⟩ = e1239 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_106_9).trans (by with_unfolding_all rfl)

theorem derivative_108_9 : e108.diff ⟨9, by decide⟩ = e1240 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_9).trans (by with_unfolding_all rfl)

theorem derivative_109_9 : e109.diff ⟨9, by decide⟩ = e1241 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_9) (congrArg (Expr.smartMul e101) derivative_108_9)).trans (by with_unfolding_all rfl)

theorem derivative_110_9 : e110.diff ⟨9, by decide⟩ = e1242 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_9) (congrArg (Expr.smartMul e86) derivative_104_9)).trans (by with_unfolding_all rfl)

theorem derivative_111_9 : e111.diff ⟨9, by decide⟩ = e1243 := (congrArg₂ Expr.smartAdd derivative_109_9 derivative_110_9).trans (by with_unfolding_all rfl)

theorem derivative_123_9 : e123.diff ⟨9, by decide⟩ = e1245 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_9) (congrArg (Expr.smartMul e115) derivative_111_9)).trans (by with_unfolding_all rfl)

theorem derivative_124_9 : e124.diff ⟨9, by decide⟩ = e1246 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_9).trans (by with_unfolding_all rfl)

theorem derivative_122_9 : e122.diff ⟨9, by decide⟩ = e1250 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_9) (congrArg (Expr.smartMul e108) derivative_97_9)).trans (by with_unfolding_all rfl)

theorem derivative_125_9 : e125.diff ⟨9, by decide⟩ = e1252 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_9) (congrArg (Expr.smartMul e124) derivative_122_9)).trans (by with_unfolding_all rfl)

theorem derivative_130_9 : e130.diff ⟨9, by decide⟩ = e1254 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_9) (congrArg (Expr.smartMul e129) derivative_125_9)).trans (by with_unfolding_all rfl)

theorem derivative_120_9 : e120.diff ⟨9, by decide⟩ = e1255 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_9).trans (by with_unfolding_all rfl)

theorem derivative_116_9 : e116.diff ⟨9, by decide⟩ = e1257 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_9) (congrArg (Expr.smartMul e101) derivative_104_9)).trans (by with_unfolding_all rfl)

theorem derivative_117_9 : e117.diff ⟨9, by decide⟩ = e1258 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_9) (congrArg (Expr.smartMul e86) derivative_108_9)).trans (by with_unfolding_all rfl)

theorem derivative_118_9 : e118.diff ⟨9, by decide⟩ = e1259 := (congrArg Expr.smartNeg derivative_117_9).trans (by with_unfolding_all rfl)

theorem derivative_119_9 : e119.diff ⟨9, by decide⟩ = e1260 := (congrArg₂ Expr.smartAdd derivative_116_9 derivative_118_9).trans (by with_unfolding_all rfl)

theorem derivative_121_9 : e121.diff ⟨9, by decide⟩ = e1262 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_9) (congrArg (Expr.smartMul e120) derivative_119_9)).trans (by with_unfolding_all rfl)

theorem derivative_131_9 : e131.diff ⟨9, by decide⟩ = e1263 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_9) (congrArg (Expr.smartMul e121) derivative_73_9)).trans (by with_unfolding_all rfl)

theorem derivative_132_9 : e132.diff ⟨9, by decide⟩ = e1264 := (congrArg₂ Expr.smartAdd derivative_130_9 derivative_131_9).trans (by with_unfolding_all rfl)

theorem derivative_149_9 : e149.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_9 : e150.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_9) (congrArg (Expr.smartMul e149) derivative_149_9)).trans (by with_unfolding_all rfl)

theorem derivative_144_9 : e144.diff ⟨9, by decide⟩ = e1266 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_9) (congrArg (Expr.smartMul e121) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_145_9 : e145.diff ⟨9, by decide⟩ = e1266 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_144_9).trans (by with_unfolding_all rfl)

theorem derivative_146_9 : e146.diff ⟨9, by decide⟩ = e1267 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_9).trans (by with_unfolding_all rfl)

theorem derivative_147_9 : e147.diff ⟨9, by decide⟩ = e1268 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_9).trans (by with_unfolding_all rfl)

theorem derivative_148_9 : e148.diff ⟨9, by decide⟩ = e1271 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_9) (congrArg (Expr.smartMul e147) derivative_121_9)).trans (by with_unfolding_all rfl)

theorem derivative_151_9 : e151.diff ⟨9, by decide⟩ = e1273 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_9) (congrArg (Expr.smartMul e148) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_152_9 : e152.diff ⟨9, by decide⟩ = e1274 := (congrArg Expr.smartNeg derivative_151_9).trans (by with_unfolding_all rfl)

theorem derivative_153_9 : e153.diff ⟨9, by decide⟩ = e1274 := (congrArg₂ Expr.smartAdd derivative_150_9 derivative_152_9).trans (by with_unfolding_all rfl)

theorem derivative_154_9 : e154.diff ⟨9, by decide⟩ = e1275 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_9).trans (by with_unfolding_all rfl)

theorem derivative_184_9 : e184.diff ⟨9, by decide⟩ = e1276 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_9).trans (by with_unfolding_all rfl)

theorem derivative_183_9 : e183.diff ⟨9, by decide⟩ = e1278 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_9) (congrArg (Expr.smartMul e148) derivative_67_9)).trans (by with_unfolding_all rfl)

theorem derivative_185_9 : e185.diff ⟨9, by decide⟩ = e1280 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_9) (congrArg (Expr.smartMul e184) derivative_183_9)).trans (by with_unfolding_all rfl)

theorem derivative_186_9 : e186.diff ⟨9, by decide⟩ = e1281 := (congrArg₂ Expr.smartAdd derivative_132_9 derivative_185_9).trans (by with_unfolding_all rfl)

theorem derivative_133_9 : e133.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_9 : e134.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_9) (congrArg (Expr.smartMul e16) derivative_133_9)).trans (by with_unfolding_all rfl)

theorem derivative_135_9 : e135.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_9) (congrArg (Expr.smartMul e134) derivative_14_9)).trans (by with_unfolding_all rfl)

theorem derivative_136_9 : e136.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_9 : e137.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_9) (congrArg (Expr.smartMul e136) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_138_9 : e138.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_9 derivative_137_9).trans (by with_unfolding_all rfl)

theorem derivative_142_9 : e142.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_9).trans (by with_unfolding_all rfl)

theorem derivative_139_9 : e139.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_9 : e140.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_9) (congrArg (Expr.smartMul e139) derivative_2_9)).trans (by with_unfolding_all rfl)

theorem derivative_141_9 : e141.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_9).trans (by with_unfolding_all rfl)

theorem derivative_143_9 : e143.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_9) (congrArg (Expr.smartMul e142) derivative_141_9)).trans (by with_unfolding_all rfl)

theorem derivative_155_9 : e155.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_9) (congrArg (Expr.smartMul e143) derivative_143_9)).trans (by with_unfolding_all rfl)

theorem derivative_156_9 : e156.diff ⟨9, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_9).trans (by with_unfolding_all rfl)

theorem derivative_157_9 : e157.diff ⟨9, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_156_9).trans (by with_unfolding_all rfl)

theorem derivative_158_9 : e158.diff ⟨9, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_9).trans (by with_unfolding_all rfl)

theorem derivative_169_9 : e169.diff ⟨9, by decide⟩ = e1283 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_9) (congrArg (Expr.smartMul e158) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_170_9 : e170.diff ⟨9, by decide⟩ = e1284 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_9) (congrArg (Expr.smartMul e143) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_171_9 : e171.diff ⟨9, by decide⟩ = e1285 := (congrArg Expr.smartNeg derivative_170_9).trans (by with_unfolding_all rfl)

theorem derivative_172_9 : e172.diff ⟨9, by decide⟩ = e1286 := (congrArg₂ Expr.smartAdd derivative_169_9 derivative_171_9).trans (by with_unfolding_all rfl)

theorem derivative_159_9 : e159.diff ⟨9, by decide⟩ = e1288 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_9) (congrArg (Expr.smartMul e158) derivative_148_9)).trans (by with_unfolding_all rfl)

theorem derivative_160_9 : e160.diff ⟨9, by decide⟩ = e1289 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_9) (congrArg (Expr.smartMul e143) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_161_9 : e161.diff ⟨9, by decide⟩ = e1290 := (congrArg₂ Expr.smartAdd derivative_159_9 derivative_160_9).trans (by with_unfolding_all rfl)

theorem derivative_162_9 : e162.diff ⟨9, by decide⟩ = e1292 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_9) (congrArg (Expr.smartMul e161) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_163_9 : e163.diff ⟨9, by decide⟩ = e1293 := (congrArg Expr.smartNeg derivative_162_9).trans (by with_unfolding_all rfl)

theorem derivative_164_9 : e164.diff ⟨9, by decide⟩ = e1293 := (congrArg₂ Expr.smartAdd derivative_27_9 derivative_163_9).trans (by with_unfolding_all rfl)

theorem derivative_165_9 : e165.diff ⟨9, by decide⟩ = e1294 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_9).trans (by with_unfolding_all rfl)

theorem derivative_166_9 : e166.diff ⟨9, by decide⟩ = e1295 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_9) (congrArg (Expr.smartMul e158) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_167_9 : e167.diff ⟨9, by decide⟩ = e1296 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_9) (congrArg (Expr.smartMul e143) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_168_9 : e168.diff ⟨9, by decide⟩ = e1297 := (congrArg₂ Expr.smartAdd derivative_166_9 derivative_167_9).trans (by with_unfolding_all rfl)

theorem derivative_180_9 : e180.diff ⟨9, by decide⟩ = e1299 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_9) (congrArg (Expr.smartMul e172) derivative_168_9)).trans (by with_unfolding_all rfl)

theorem derivative_181_9 : e181.diff ⟨9, by decide⟩ = e1300 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_9).trans (by with_unfolding_all rfl)

theorem derivative_179_9 : e179.diff ⟨9, by decide⟩ = e1304 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_9) (congrArg (Expr.smartMul e165) derivative_154_9)).trans (by with_unfolding_all rfl)

theorem derivative_182_9 : e182.diff ⟨9, by decide⟩ = e1306 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_9) (congrArg (Expr.smartMul e181) derivative_179_9)).trans (by with_unfolding_all rfl)

theorem derivative_187_9 : e187.diff ⟨9, by decide⟩ = e1308 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_9) (congrArg (Expr.smartMul e186) derivative_182_9)).trans (by with_unfolding_all rfl)

theorem derivative_177_9 : e177.diff ⟨9, by decide⟩ = e1309 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_9).trans (by with_unfolding_all rfl)

theorem derivative_173_9 : e173.diff ⟨9, by decide⟩ = e1311 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_9) (congrArg (Expr.smartMul e158) derivative_161_9)).trans (by with_unfolding_all rfl)

theorem derivative_174_9 : e174.diff ⟨9, by decide⟩ = e1312 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_9) (congrArg (Expr.smartMul e143) derivative_165_9)).trans (by with_unfolding_all rfl)

theorem derivative_175_9 : e175.diff ⟨9, by decide⟩ = e1313 := (congrArg Expr.smartNeg derivative_174_9).trans (by with_unfolding_all rfl)

theorem derivative_176_9 : e176.diff ⟨9, by decide⟩ = e1314 := (congrArg₂ Expr.smartAdd derivative_173_9 derivative_175_9).trans (by with_unfolding_all rfl)

theorem derivative_178_9 : e178.diff ⟨9, by decide⟩ = e1316 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_9) (congrArg (Expr.smartMul e177) derivative_176_9)).trans (by with_unfolding_all rfl)

theorem derivative_188_9 : e188.diff ⟨9, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_9 : e189.diff ⟨9, by decide⟩ = e1317 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_9) (congrArg (Expr.smartMul e178) derivative_188_9)).trans (by with_unfolding_all rfl)

theorem derivative_190_9 : e190.diff ⟨9, by decide⟩ = e1318 := (congrArg₂ Expr.smartAdd derivative_187_9 derivative_189_9).trans (by with_unfolding_all rfl)

theorem derivative_9_10 : e9.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_10 : e3.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_10 : e1.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_10 : e0.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_10 : e2.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_10) (congrArg (Expr.smartMul e1) derivative_0_10)).trans (by with_unfolding_all rfl)

theorem derivative_4_10 : e4.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_10) (congrArg (Expr.smartMul e3) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_6_10 : e6.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_10).trans (by with_unfolding_all rfl)

theorem derivative_7_10 : e7.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_10).trans (by with_unfolding_all rfl)

theorem derivative_5_10 : e5.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_10).trans (by with_unfolding_all rfl)

theorem derivative_8_10 : e8.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_10) (congrArg (Expr.smartMul e7) derivative_5_10)).trans (by with_unfolding_all rfl)

theorem derivative_10_10 : e10.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_10 : e11.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_10) (congrArg (Expr.smartMul e8) derivative_10_10)).trans (by with_unfolding_all rfl)

theorem derivative_12_10 : e12.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_10 derivative_11_10).trans (by with_unfolding_all rfl)

theorem derivative_33_10 : e33.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_10 : e34.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_10) (congrArg (Expr.smartMul e33) derivative_33_10)).trans (by with_unfolding_all rfl)

theorem derivative_27_10 : e27.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_10 : e28.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_10) (congrArg (Expr.smartMul e8) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_29_10 : e29.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_28_10).trans (by with_unfolding_all rfl)

theorem derivative_30_10 : e30.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_10).trans (by with_unfolding_all rfl)

theorem derivative_31_10 : e31.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_10).trans (by with_unfolding_all rfl)

theorem derivative_32_10 : e32.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_10) (congrArg (Expr.smartMul e31) derivative_8_10)).trans (by with_unfolding_all rfl)

theorem derivative_35_10 : e35.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_10) (congrArg (Expr.smartMul e32) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_36_10 : e36.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_10).trans (by with_unfolding_all rfl)

theorem derivative_37_10 : e37.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_10 derivative_36_10).trans (by with_unfolding_all rfl)

theorem derivative_38_10 : e38.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_10).trans (by with_unfolding_all rfl)

theorem derivative_69_10 : e69.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_10).trans (by with_unfolding_all rfl)

theorem derivative_67_10 : e67.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_10 : e68.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_10) (congrArg (Expr.smartMul e32) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_70_10 : e70.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_10) (congrArg (Expr.smartMul e69) derivative_68_10)).trans (by with_unfolding_all rfl)

theorem derivative_71_10 : e71.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_10 derivative_70_10).trans (by with_unfolding_all rfl)

theorem derivative_16_10 : e16.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_10 : e15.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_10 : e17.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_10) (congrArg (Expr.smartMul e16) derivative_15_10)).trans (by with_unfolding_all rfl)

theorem derivative_13_10 : e13.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_10 : e14.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_10) (congrArg (Expr.smartMul e0) derivative_13_10)).trans (by with_unfolding_all rfl)

theorem derivative_18_10 : e18.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_10) (congrArg (Expr.smartMul e17) derivative_14_10)).trans (by with_unfolding_all rfl)

theorem derivative_19_10 : e19.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_10 : e20.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_10) (congrArg (Expr.smartMul e19) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_21_10 : e21.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_10 derivative_20_10).trans (by with_unfolding_all rfl)

theorem derivative_25_10 : e25.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_10).trans (by with_unfolding_all rfl)

theorem derivative_22_10 : e22.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_10 : e23.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_10) (congrArg (Expr.smartMul e22) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_24_10 : e24.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_10).trans (by with_unfolding_all rfl)

theorem derivative_26_10 : e26.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_10) (congrArg (Expr.smartMul e25) derivative_24_10)).trans (by with_unfolding_all rfl)

theorem derivative_39_10 : e39.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_10) (congrArg (Expr.smartMul e26) derivative_26_10)).trans (by with_unfolding_all rfl)

theorem derivative_40_10 : e40.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_10).trans (by with_unfolding_all rfl)

theorem derivative_41_10 : e41.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_40_10).trans (by with_unfolding_all rfl)

theorem derivative_42_10 : e42.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_10).trans (by with_unfolding_all rfl)

theorem derivative_53_10 : e53.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_10) (congrArg (Expr.smartMul e42) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_54_10 : e54.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_10) (congrArg (Expr.smartMul e26) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_55_10 : e55.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_10).trans (by with_unfolding_all rfl)

theorem derivative_56_10 : e56.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_10 derivative_55_10).trans (by with_unfolding_all rfl)

theorem derivative_43_10 : e43.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_10) (congrArg (Expr.smartMul e42) derivative_32_10)).trans (by with_unfolding_all rfl)

theorem derivative_44_10 : e44.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_10) (congrArg (Expr.smartMul e26) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_45_10 : e45.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_10 derivative_44_10).trans (by with_unfolding_all rfl)

theorem derivative_46_10 : e46.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_10) (congrArg (Expr.smartMul e45) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_47_10 : e47.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_10).trans (by with_unfolding_all rfl)

theorem derivative_48_10 : e48.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_47_10).trans (by with_unfolding_all rfl)

theorem derivative_49_10 : e49.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_10).trans (by with_unfolding_all rfl)

theorem derivative_50_10 : e50.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_10) (congrArg (Expr.smartMul e42) derivative_49_10)).trans (by with_unfolding_all rfl)

theorem derivative_51_10 : e51.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_10) (congrArg (Expr.smartMul e26) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_52_10 : e52.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_10 derivative_51_10).trans (by with_unfolding_all rfl)

theorem derivative_64_10 : e64.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_10) (congrArg (Expr.smartMul e56) derivative_52_10)).trans (by with_unfolding_all rfl)

theorem derivative_65_10 : e65.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_10).trans (by with_unfolding_all rfl)

theorem derivative_63_10 : e63.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_10) (congrArg (Expr.smartMul e49) derivative_38_10)).trans (by with_unfolding_all rfl)

theorem derivative_66_10 : e66.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_10) (congrArg (Expr.smartMul e65) derivative_63_10)).trans (by with_unfolding_all rfl)

theorem derivative_72_10 : e72.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_10) (congrArg (Expr.smartMul e71) derivative_66_10)).trans (by with_unfolding_all rfl)

theorem derivative_61_10 : e61.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_10).trans (by with_unfolding_all rfl)

theorem derivative_57_10 : e57.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_10) (congrArg (Expr.smartMul e42) derivative_45_10)).trans (by with_unfolding_all rfl)

theorem derivative_58_10 : e58.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_10) (congrArg (Expr.smartMul e26) derivative_49_10)).trans (by with_unfolding_all rfl)

theorem derivative_59_10 : e59.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_10).trans (by with_unfolding_all rfl)

theorem derivative_60_10 : e60.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_10 derivative_59_10).trans (by with_unfolding_all rfl)

theorem derivative_62_10 : e62.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_10) (congrArg (Expr.smartMul e61) derivative_60_10)).trans (by with_unfolding_all rfl)

theorem derivative_73_10 : e73.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_10 : e74.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_10) (congrArg (Expr.smartMul e62) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_75_10 : e75.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_10 derivative_74_10).trans (by with_unfolding_all rfl)

theorem derivative_92_10 : e92.diff ⟨10, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_93_10 : e93.diff ⟨10, by decide⟩ = e1319 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_10) (congrArg (Expr.smartMul e92) derivative_92_10)).trans (by with_unfolding_all rfl)

theorem derivative_87_10 : e87.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_10) (congrArg (Expr.smartMul e62) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_88_10 : e88.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_87_10).trans (by with_unfolding_all rfl)

theorem derivative_89_10 : e89.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_10).trans (by with_unfolding_all rfl)

theorem derivative_90_10 : e90.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_10).trans (by with_unfolding_all rfl)

theorem derivative_91_10 : e91.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_10) (congrArg (Expr.smartMul e90) derivative_62_10)).trans (by with_unfolding_all rfl)

theorem derivative_94_10 : e94.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_10) (congrArg (Expr.smartMul e91) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_95_10 : e95.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_10).trans (by with_unfolding_all rfl)

theorem derivative_96_10 : e96.diff ⟨10, by decide⟩ = e1319 := (congrArg₂ Expr.smartAdd derivative_93_10 derivative_95_10).trans (by with_unfolding_all rfl)

theorem derivative_97_10 : e97.diff ⟨10, by decide⟩ = e1320 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_10).trans (by with_unfolding_all rfl)

theorem derivative_127_10 : e127.diff ⟨10, by decide⟩ = e1321 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_10).trans (by with_unfolding_all rfl)

theorem derivative_126_10 : e126.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_10) (congrArg (Expr.smartMul e91) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_128_10 : e128.diff ⟨10, by decide⟩ = e1322 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_10) (congrArg (Expr.smartMul e127) derivative_126_10)).trans (by with_unfolding_all rfl)

theorem derivative_129_10 : e129.diff ⟨10, by decide⟩ = e1322 := (congrArg₂ Expr.smartAdd derivative_75_10 derivative_128_10).trans (by with_unfolding_all rfl)

theorem derivative_76_10 : e76.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_10 : e77.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_10) (congrArg (Expr.smartMul e16) derivative_76_10)).trans (by with_unfolding_all rfl)

theorem derivative_78_10 : e78.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_10) (congrArg (Expr.smartMul e77) derivative_14_10)).trans (by with_unfolding_all rfl)

theorem derivative_79_10 : e79.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_10 : e80.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_10) (congrArg (Expr.smartMul e79) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_81_10 : e81.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_10 derivative_80_10).trans (by with_unfolding_all rfl)

theorem derivative_85_10 : e85.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_10).trans (by with_unfolding_all rfl)

theorem derivative_82_10 : e82.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_10 : e83.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_10) (congrArg (Expr.smartMul e82) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_84_10 : e84.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_10).trans (by with_unfolding_all rfl)

theorem derivative_86_10 : e86.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_10) (congrArg (Expr.smartMul e85) derivative_84_10)).trans (by with_unfolding_all rfl)

theorem derivative_98_10 : e98.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_10) (congrArg (Expr.smartMul e86) derivative_86_10)).trans (by with_unfolding_all rfl)

theorem derivative_99_10 : e99.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_10).trans (by with_unfolding_all rfl)

theorem derivative_100_10 : e100.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_99_10).trans (by with_unfolding_all rfl)

theorem derivative_101_10 : e101.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_10).trans (by with_unfolding_all rfl)

theorem derivative_112_10 : e112.diff ⟨10, by decide⟩ = e1324 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_10) (congrArg (Expr.smartMul e101) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_113_10 : e113.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_10) (congrArg (Expr.smartMul e86) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_114_10 : e114.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_10).trans (by with_unfolding_all rfl)

theorem derivative_115_10 : e115.diff ⟨10, by decide⟩ = e1324 := (congrArg₂ Expr.smartAdd derivative_112_10 derivative_114_10).trans (by with_unfolding_all rfl)

theorem derivative_102_10 : e102.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_10) (congrArg (Expr.smartMul e101) derivative_91_10)).trans (by with_unfolding_all rfl)

theorem derivative_103_10 : e103.diff ⟨10, by decide⟩ = e1326 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_10) (congrArg (Expr.smartMul e86) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_104_10 : e104.diff ⟨10, by decide⟩ = e1326 := (congrArg₂ Expr.smartAdd derivative_102_10 derivative_103_10).trans (by with_unfolding_all rfl)

theorem derivative_105_10 : e105.diff ⟨10, by decide⟩ = e1328 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_10) (congrArg (Expr.smartMul e104) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_106_10 : e106.diff ⟨10, by decide⟩ = e1329 := (congrArg Expr.smartNeg derivative_105_10).trans (by with_unfolding_all rfl)

theorem derivative_107_10 : e107.diff ⟨10, by decide⟩ = e1329 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_106_10).trans (by with_unfolding_all rfl)

theorem derivative_108_10 : e108.diff ⟨10, by decide⟩ = e1330 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_10).trans (by with_unfolding_all rfl)

theorem derivative_109_10 : e109.diff ⟨10, by decide⟩ = e1331 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_10) (congrArg (Expr.smartMul e101) derivative_108_10)).trans (by with_unfolding_all rfl)

theorem derivative_110_10 : e110.diff ⟨10, by decide⟩ = e1332 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_10) (congrArg (Expr.smartMul e86) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_111_10 : e111.diff ⟨10, by decide⟩ = e1333 := (congrArg₂ Expr.smartAdd derivative_109_10 derivative_110_10).trans (by with_unfolding_all rfl)

theorem derivative_123_10 : e123.diff ⟨10, by decide⟩ = e1335 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_10) (congrArg (Expr.smartMul e115) derivative_111_10)).trans (by with_unfolding_all rfl)

theorem derivative_124_10 : e124.diff ⟨10, by decide⟩ = e1336 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_10).trans (by with_unfolding_all rfl)

theorem derivative_122_10 : e122.diff ⟨10, by decide⟩ = e1340 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_10) (congrArg (Expr.smartMul e108) derivative_97_10)).trans (by with_unfolding_all rfl)

theorem derivative_125_10 : e125.diff ⟨10, by decide⟩ = e1342 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_10) (congrArg (Expr.smartMul e124) derivative_122_10)).trans (by with_unfolding_all rfl)

theorem derivative_130_10 : e130.diff ⟨10, by decide⟩ = e1344 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_10) (congrArg (Expr.smartMul e129) derivative_125_10)).trans (by with_unfolding_all rfl)

theorem derivative_120_10 : e120.diff ⟨10, by decide⟩ = e1345 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_10).trans (by with_unfolding_all rfl)

theorem derivative_116_10 : e116.diff ⟨10, by decide⟩ = e1347 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_10) (congrArg (Expr.smartMul e101) derivative_104_10)).trans (by with_unfolding_all rfl)

theorem derivative_117_10 : e117.diff ⟨10, by decide⟩ = e1348 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_10) (congrArg (Expr.smartMul e86) derivative_108_10)).trans (by with_unfolding_all rfl)

theorem derivative_118_10 : e118.diff ⟨10, by decide⟩ = e1349 := (congrArg Expr.smartNeg derivative_117_10).trans (by with_unfolding_all rfl)

theorem derivative_119_10 : e119.diff ⟨10, by decide⟩ = e1350 := (congrArg₂ Expr.smartAdd derivative_116_10 derivative_118_10).trans (by with_unfolding_all rfl)

theorem derivative_121_10 : e121.diff ⟨10, by decide⟩ = e1352 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_10) (congrArg (Expr.smartMul e120) derivative_119_10)).trans (by with_unfolding_all rfl)

theorem derivative_131_10 : e131.diff ⟨10, by decide⟩ = e1353 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_10) (congrArg (Expr.smartMul e121) derivative_73_10)).trans (by with_unfolding_all rfl)

theorem derivative_132_10 : e132.diff ⟨10, by decide⟩ = e1354 := (congrArg₂ Expr.smartAdd derivative_130_10 derivative_131_10).trans (by with_unfolding_all rfl)

theorem derivative_149_10 : e149.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_10 : e150.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_10) (congrArg (Expr.smartMul e149) derivative_149_10)).trans (by with_unfolding_all rfl)

theorem derivative_144_10 : e144.diff ⟨10, by decide⟩ = e1356 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_10) (congrArg (Expr.smartMul e121) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_145_10 : e145.diff ⟨10, by decide⟩ = e1356 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_144_10).trans (by with_unfolding_all rfl)

theorem derivative_146_10 : e146.diff ⟨10, by decide⟩ = e1357 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_10).trans (by with_unfolding_all rfl)

theorem derivative_147_10 : e147.diff ⟨10, by decide⟩ = e1358 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_10).trans (by with_unfolding_all rfl)

theorem derivative_148_10 : e148.diff ⟨10, by decide⟩ = e1361 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_10) (congrArg (Expr.smartMul e147) derivative_121_10)).trans (by with_unfolding_all rfl)

theorem derivative_151_10 : e151.diff ⟨10, by decide⟩ = e1363 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_10) (congrArg (Expr.smartMul e148) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_152_10 : e152.diff ⟨10, by decide⟩ = e1364 := (congrArg Expr.smartNeg derivative_151_10).trans (by with_unfolding_all rfl)

theorem derivative_153_10 : e153.diff ⟨10, by decide⟩ = e1364 := (congrArg₂ Expr.smartAdd derivative_150_10 derivative_152_10).trans (by with_unfolding_all rfl)

theorem derivative_154_10 : e154.diff ⟨10, by decide⟩ = e1365 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_10).trans (by with_unfolding_all rfl)

theorem derivative_184_10 : e184.diff ⟨10, by decide⟩ = e1366 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_10).trans (by with_unfolding_all rfl)

theorem derivative_183_10 : e183.diff ⟨10, by decide⟩ = e1368 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_10) (congrArg (Expr.smartMul e148) derivative_67_10)).trans (by with_unfolding_all rfl)

theorem derivative_185_10 : e185.diff ⟨10, by decide⟩ = e1370 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_10) (congrArg (Expr.smartMul e184) derivative_183_10)).trans (by with_unfolding_all rfl)

theorem derivative_186_10 : e186.diff ⟨10, by decide⟩ = e1371 := (congrArg₂ Expr.smartAdd derivative_132_10 derivative_185_10).trans (by with_unfolding_all rfl)

theorem derivative_133_10 : e133.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_10 : e134.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_10) (congrArg (Expr.smartMul e16) derivative_133_10)).trans (by with_unfolding_all rfl)

theorem derivative_135_10 : e135.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_10) (congrArg (Expr.smartMul e134) derivative_14_10)).trans (by with_unfolding_all rfl)

theorem derivative_136_10 : e136.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_10 : e137.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_10) (congrArg (Expr.smartMul e136) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_138_10 : e138.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_10 derivative_137_10).trans (by with_unfolding_all rfl)

theorem derivative_142_10 : e142.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_10).trans (by with_unfolding_all rfl)

theorem derivative_139_10 : e139.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_10 : e140.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_10) (congrArg (Expr.smartMul e139) derivative_2_10)).trans (by with_unfolding_all rfl)

theorem derivative_141_10 : e141.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_10).trans (by with_unfolding_all rfl)

theorem derivative_143_10 : e143.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_10) (congrArg (Expr.smartMul e142) derivative_141_10)).trans (by with_unfolding_all rfl)

theorem derivative_155_10 : e155.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_10) (congrArg (Expr.smartMul e143) derivative_143_10)).trans (by with_unfolding_all rfl)

theorem derivative_156_10 : e156.diff ⟨10, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_10).trans (by with_unfolding_all rfl)

theorem derivative_157_10 : e157.diff ⟨10, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_156_10).trans (by with_unfolding_all rfl)

theorem derivative_158_10 : e158.diff ⟨10, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_10).trans (by with_unfolding_all rfl)

theorem derivative_169_10 : e169.diff ⟨10, by decide⟩ = e1373 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_10) (congrArg (Expr.smartMul e158) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_170_10 : e170.diff ⟨10, by decide⟩ = e1374 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_10) (congrArg (Expr.smartMul e143) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_171_10 : e171.diff ⟨10, by decide⟩ = e1375 := (congrArg Expr.smartNeg derivative_170_10).trans (by with_unfolding_all rfl)

theorem derivative_172_10 : e172.diff ⟨10, by decide⟩ = e1376 := (congrArg₂ Expr.smartAdd derivative_169_10 derivative_171_10).trans (by with_unfolding_all rfl)

theorem derivative_159_10 : e159.diff ⟨10, by decide⟩ = e1378 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_10) (congrArg (Expr.smartMul e158) derivative_148_10)).trans (by with_unfolding_all rfl)

theorem derivative_160_10 : e160.diff ⟨10, by decide⟩ = e1379 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_10) (congrArg (Expr.smartMul e143) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_161_10 : e161.diff ⟨10, by decide⟩ = e1380 := (congrArg₂ Expr.smartAdd derivative_159_10 derivative_160_10).trans (by with_unfolding_all rfl)

theorem derivative_162_10 : e162.diff ⟨10, by decide⟩ = e1382 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_10) (congrArg (Expr.smartMul e161) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_163_10 : e163.diff ⟨10, by decide⟩ = e1383 := (congrArg Expr.smartNeg derivative_162_10).trans (by with_unfolding_all rfl)

theorem derivative_164_10 : e164.diff ⟨10, by decide⟩ = e1383 := (congrArg₂ Expr.smartAdd derivative_27_10 derivative_163_10).trans (by with_unfolding_all rfl)

theorem derivative_165_10 : e165.diff ⟨10, by decide⟩ = e1384 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_10).trans (by with_unfolding_all rfl)

theorem derivative_166_10 : e166.diff ⟨10, by decide⟩ = e1385 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_10) (congrArg (Expr.smartMul e158) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_167_10 : e167.diff ⟨10, by decide⟩ = e1386 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_10) (congrArg (Expr.smartMul e143) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_168_10 : e168.diff ⟨10, by decide⟩ = e1387 := (congrArg₂ Expr.smartAdd derivative_166_10 derivative_167_10).trans (by with_unfolding_all rfl)

theorem derivative_180_10 : e180.diff ⟨10, by decide⟩ = e1389 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_10) (congrArg (Expr.smartMul e172) derivative_168_10)).trans (by with_unfolding_all rfl)

theorem derivative_181_10 : e181.diff ⟨10, by decide⟩ = e1390 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_10).trans (by with_unfolding_all rfl)

theorem derivative_179_10 : e179.diff ⟨10, by decide⟩ = e1394 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_10) (congrArg (Expr.smartMul e165) derivative_154_10)).trans (by with_unfolding_all rfl)

theorem derivative_182_10 : e182.diff ⟨10, by decide⟩ = e1396 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_10) (congrArg (Expr.smartMul e181) derivative_179_10)).trans (by with_unfolding_all rfl)

theorem derivative_187_10 : e187.diff ⟨10, by decide⟩ = e1398 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_10) (congrArg (Expr.smartMul e186) derivative_182_10)).trans (by with_unfolding_all rfl)

theorem derivative_177_10 : e177.diff ⟨10, by decide⟩ = e1399 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_10).trans (by with_unfolding_all rfl)

theorem derivative_173_10 : e173.diff ⟨10, by decide⟩ = e1401 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_10) (congrArg (Expr.smartMul e158) derivative_161_10)).trans (by with_unfolding_all rfl)

theorem derivative_174_10 : e174.diff ⟨10, by decide⟩ = e1402 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_10) (congrArg (Expr.smartMul e143) derivative_165_10)).trans (by with_unfolding_all rfl)

theorem derivative_175_10 : e175.diff ⟨10, by decide⟩ = e1403 := (congrArg Expr.smartNeg derivative_174_10).trans (by with_unfolding_all rfl)

theorem derivative_176_10 : e176.diff ⟨10, by decide⟩ = e1404 := (congrArg₂ Expr.smartAdd derivative_173_10 derivative_175_10).trans (by with_unfolding_all rfl)

theorem derivative_178_10 : e178.diff ⟨10, by decide⟩ = e1406 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_10) (congrArg (Expr.smartMul e177) derivative_176_10)).trans (by with_unfolding_all rfl)

theorem derivative_188_10 : e188.diff ⟨10, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_10 : e189.diff ⟨10, by decide⟩ = e1407 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_10) (congrArg (Expr.smartMul e178) derivative_188_10)).trans (by with_unfolding_all rfl)

theorem derivative_190_10 : e190.diff ⟨10, by decide⟩ = e1408 := (congrArg₂ Expr.smartAdd derivative_187_10 derivative_189_10).trans (by with_unfolding_all rfl)

theorem derivative_9_11 : e9.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_11 : e3.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_11 : e1.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_11 : e0.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_11 : e2.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_11) (congrArg (Expr.smartMul e1) derivative_0_11)).trans (by with_unfolding_all rfl)

theorem derivative_4_11 : e4.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_11) (congrArg (Expr.smartMul e3) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_6_11 : e6.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_11).trans (by with_unfolding_all rfl)

theorem derivative_7_11 : e7.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_11).trans (by with_unfolding_all rfl)

theorem derivative_5_11 : e5.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_11).trans (by with_unfolding_all rfl)

theorem derivative_8_11 : e8.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_11) (congrArg (Expr.smartMul e7) derivative_5_11)).trans (by with_unfolding_all rfl)

theorem derivative_10_11 : e10.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_11 : e11.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_11) (congrArg (Expr.smartMul e8) derivative_10_11)).trans (by with_unfolding_all rfl)

theorem derivative_12_11 : e12.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_11 derivative_11_11).trans (by with_unfolding_all rfl)

theorem derivative_33_11 : e33.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_11 : e34.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_11) (congrArg (Expr.smartMul e33) derivative_33_11)).trans (by with_unfolding_all rfl)

theorem derivative_27_11 : e27.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_11 : e28.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_11) (congrArg (Expr.smartMul e8) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_29_11 : e29.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_28_11).trans (by with_unfolding_all rfl)

theorem derivative_30_11 : e30.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_11).trans (by with_unfolding_all rfl)

theorem derivative_31_11 : e31.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_11).trans (by with_unfolding_all rfl)

theorem derivative_32_11 : e32.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_11) (congrArg (Expr.smartMul e31) derivative_8_11)).trans (by with_unfolding_all rfl)

theorem derivative_35_11 : e35.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_11) (congrArg (Expr.smartMul e32) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_36_11 : e36.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_11).trans (by with_unfolding_all rfl)

theorem derivative_37_11 : e37.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_11 derivative_36_11).trans (by with_unfolding_all rfl)

theorem derivative_38_11 : e38.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_11).trans (by with_unfolding_all rfl)

theorem derivative_69_11 : e69.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_11).trans (by with_unfolding_all rfl)

theorem derivative_67_11 : e67.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_11 : e68.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_11) (congrArg (Expr.smartMul e32) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_70_11 : e70.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_11) (congrArg (Expr.smartMul e69) derivative_68_11)).trans (by with_unfolding_all rfl)

theorem derivative_71_11 : e71.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_11 derivative_70_11).trans (by with_unfolding_all rfl)

theorem derivative_16_11 : e16.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_11 : e15.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_11 : e17.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_11) (congrArg (Expr.smartMul e16) derivative_15_11)).trans (by with_unfolding_all rfl)

theorem derivative_13_11 : e13.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_11 : e14.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_11) (congrArg (Expr.smartMul e0) derivative_13_11)).trans (by with_unfolding_all rfl)

theorem derivative_18_11 : e18.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_11) (congrArg (Expr.smartMul e17) derivative_14_11)).trans (by with_unfolding_all rfl)

theorem derivative_19_11 : e19.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_11 : e20.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_11) (congrArg (Expr.smartMul e19) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_21_11 : e21.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_11 derivative_20_11).trans (by with_unfolding_all rfl)

theorem derivative_25_11 : e25.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_11).trans (by with_unfolding_all rfl)

theorem derivative_22_11 : e22.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_11 : e23.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_11) (congrArg (Expr.smartMul e22) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_24_11 : e24.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_11).trans (by with_unfolding_all rfl)

theorem derivative_26_11 : e26.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_11) (congrArg (Expr.smartMul e25) derivative_24_11)).trans (by with_unfolding_all rfl)

theorem derivative_39_11 : e39.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_11) (congrArg (Expr.smartMul e26) derivative_26_11)).trans (by with_unfolding_all rfl)

theorem derivative_40_11 : e40.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_11).trans (by with_unfolding_all rfl)

theorem derivative_41_11 : e41.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_40_11).trans (by with_unfolding_all rfl)

theorem derivative_42_11 : e42.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_11).trans (by with_unfolding_all rfl)

theorem derivative_53_11 : e53.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_11) (congrArg (Expr.smartMul e42) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_54_11 : e54.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_11) (congrArg (Expr.smartMul e26) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_55_11 : e55.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_11).trans (by with_unfolding_all rfl)

theorem derivative_56_11 : e56.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_11 derivative_55_11).trans (by with_unfolding_all rfl)

theorem derivative_43_11 : e43.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_11) (congrArg (Expr.smartMul e42) derivative_32_11)).trans (by with_unfolding_all rfl)

theorem derivative_44_11 : e44.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_11) (congrArg (Expr.smartMul e26) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_45_11 : e45.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_11 derivative_44_11).trans (by with_unfolding_all rfl)

theorem derivative_46_11 : e46.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_11) (congrArg (Expr.smartMul e45) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_47_11 : e47.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_11).trans (by with_unfolding_all rfl)

theorem derivative_48_11 : e48.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_47_11).trans (by with_unfolding_all rfl)

theorem derivative_49_11 : e49.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_11).trans (by with_unfolding_all rfl)

theorem derivative_50_11 : e50.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_11) (congrArg (Expr.smartMul e42) derivative_49_11)).trans (by with_unfolding_all rfl)

theorem derivative_51_11 : e51.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_11) (congrArg (Expr.smartMul e26) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_52_11 : e52.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_11 derivative_51_11).trans (by with_unfolding_all rfl)

theorem derivative_64_11 : e64.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_11) (congrArg (Expr.smartMul e56) derivative_52_11)).trans (by with_unfolding_all rfl)

theorem derivative_65_11 : e65.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_11).trans (by with_unfolding_all rfl)

theorem derivative_63_11 : e63.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_11) (congrArg (Expr.smartMul e49) derivative_38_11)).trans (by with_unfolding_all rfl)

theorem derivative_66_11 : e66.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_11) (congrArg (Expr.smartMul e65) derivative_63_11)).trans (by with_unfolding_all rfl)

theorem derivative_72_11 : e72.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_11) (congrArg (Expr.smartMul e71) derivative_66_11)).trans (by with_unfolding_all rfl)

theorem derivative_61_11 : e61.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_11).trans (by with_unfolding_all rfl)

theorem derivative_57_11 : e57.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_11) (congrArg (Expr.smartMul e42) derivative_45_11)).trans (by with_unfolding_all rfl)

theorem derivative_58_11 : e58.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_11) (congrArg (Expr.smartMul e26) derivative_49_11)).trans (by with_unfolding_all rfl)

theorem derivative_59_11 : e59.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_11).trans (by with_unfolding_all rfl)

theorem derivative_60_11 : e60.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_11 derivative_59_11).trans (by with_unfolding_all rfl)

theorem derivative_62_11 : e62.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_11) (congrArg (Expr.smartMul e61) derivative_60_11)).trans (by with_unfolding_all rfl)

theorem derivative_73_11 : e73.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_11 : e74.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_11) (congrArg (Expr.smartMul e62) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_75_11 : e75.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_11 derivative_74_11).trans (by with_unfolding_all rfl)

theorem derivative_92_11 : e92.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_11 : e93.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_11) (congrArg (Expr.smartMul e92) derivative_92_11)).trans (by with_unfolding_all rfl)

theorem derivative_87_11 : e87.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_11) (congrArg (Expr.smartMul e62) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_88_11 : e88.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_87_11).trans (by with_unfolding_all rfl)

theorem derivative_89_11 : e89.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_11).trans (by with_unfolding_all rfl)

theorem derivative_90_11 : e90.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_11).trans (by with_unfolding_all rfl)

theorem derivative_91_11 : e91.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_11) (congrArg (Expr.smartMul e90) derivative_62_11)).trans (by with_unfolding_all rfl)

theorem derivative_94_11 : e94.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_11) (congrArg (Expr.smartMul e91) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_95_11 : e95.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_11).trans (by with_unfolding_all rfl)

theorem derivative_96_11 : e96.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_11 derivative_95_11).trans (by with_unfolding_all rfl)

theorem derivative_97_11 : e97.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_11).trans (by with_unfolding_all rfl)

theorem derivative_127_11 : e127.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_11).trans (by with_unfolding_all rfl)

theorem derivative_126_11 : e126.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_11) (congrArg (Expr.smartMul e91) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_128_11 : e128.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_11) (congrArg (Expr.smartMul e127) derivative_126_11)).trans (by with_unfolding_all rfl)

theorem derivative_129_11 : e129.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_11 derivative_128_11).trans (by with_unfolding_all rfl)

theorem derivative_76_11 : e76.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_11 : e77.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_11) (congrArg (Expr.smartMul e16) derivative_76_11)).trans (by with_unfolding_all rfl)

theorem derivative_78_11 : e78.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_11) (congrArg (Expr.smartMul e77) derivative_14_11)).trans (by with_unfolding_all rfl)

theorem derivative_79_11 : e79.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_11 : e80.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_11) (congrArg (Expr.smartMul e79) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_81_11 : e81.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_11 derivative_80_11).trans (by with_unfolding_all rfl)

theorem derivative_85_11 : e85.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_11).trans (by with_unfolding_all rfl)

theorem derivative_82_11 : e82.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_11 : e83.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_11) (congrArg (Expr.smartMul e82) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_84_11 : e84.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_11).trans (by with_unfolding_all rfl)

theorem derivative_86_11 : e86.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_11) (congrArg (Expr.smartMul e85) derivative_84_11)).trans (by with_unfolding_all rfl)

theorem derivative_98_11 : e98.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_11) (congrArg (Expr.smartMul e86) derivative_86_11)).trans (by with_unfolding_all rfl)

theorem derivative_99_11 : e99.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_11).trans (by with_unfolding_all rfl)

theorem derivative_100_11 : e100.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_99_11).trans (by with_unfolding_all rfl)

theorem derivative_101_11 : e101.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_11).trans (by with_unfolding_all rfl)

theorem derivative_112_11 : e112.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_11) (congrArg (Expr.smartMul e101) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_113_11 : e113.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_11) (congrArg (Expr.smartMul e86) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_114_11 : e114.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_11).trans (by with_unfolding_all rfl)

theorem derivative_115_11 : e115.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_11 derivative_114_11).trans (by with_unfolding_all rfl)

theorem derivative_102_11 : e102.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_11) (congrArg (Expr.smartMul e101) derivative_91_11)).trans (by with_unfolding_all rfl)

theorem derivative_103_11 : e103.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_11) (congrArg (Expr.smartMul e86) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_104_11 : e104.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_11 derivative_103_11).trans (by with_unfolding_all rfl)

theorem derivative_105_11 : e105.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_11) (congrArg (Expr.smartMul e104) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_106_11 : e106.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_11).trans (by with_unfolding_all rfl)

theorem derivative_107_11 : e107.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_106_11).trans (by with_unfolding_all rfl)

theorem derivative_108_11 : e108.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_11).trans (by with_unfolding_all rfl)

theorem derivative_109_11 : e109.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_11) (congrArg (Expr.smartMul e101) derivative_108_11)).trans (by with_unfolding_all rfl)

theorem derivative_110_11 : e110.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_11) (congrArg (Expr.smartMul e86) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_111_11 : e111.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_11 derivative_110_11).trans (by with_unfolding_all rfl)

theorem derivative_123_11 : e123.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_11) (congrArg (Expr.smartMul e115) derivative_111_11)).trans (by with_unfolding_all rfl)

theorem derivative_124_11 : e124.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_11).trans (by with_unfolding_all rfl)

theorem derivative_122_11 : e122.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_11) (congrArg (Expr.smartMul e108) derivative_97_11)).trans (by with_unfolding_all rfl)

theorem derivative_125_11 : e125.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_11) (congrArg (Expr.smartMul e124) derivative_122_11)).trans (by with_unfolding_all rfl)

theorem derivative_130_11 : e130.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_11) (congrArg (Expr.smartMul e129) derivative_125_11)).trans (by with_unfolding_all rfl)

theorem derivative_120_11 : e120.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_11).trans (by with_unfolding_all rfl)

theorem derivative_116_11 : e116.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_11) (congrArg (Expr.smartMul e101) derivative_104_11)).trans (by with_unfolding_all rfl)

theorem derivative_117_11 : e117.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_11) (congrArg (Expr.smartMul e86) derivative_108_11)).trans (by with_unfolding_all rfl)

theorem derivative_118_11 : e118.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_11).trans (by with_unfolding_all rfl)

theorem derivative_119_11 : e119.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_11 derivative_118_11).trans (by with_unfolding_all rfl)

theorem derivative_121_11 : e121.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_11) (congrArg (Expr.smartMul e120) derivative_119_11)).trans (by with_unfolding_all rfl)

theorem derivative_131_11 : e131.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_11) (congrArg (Expr.smartMul e121) derivative_73_11)).trans (by with_unfolding_all rfl)

theorem derivative_132_11 : e132.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_130_11 derivative_131_11).trans (by with_unfolding_all rfl)

theorem derivative_149_11 : e149.diff ⟨11, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_150_11 : e150.diff ⟨11, by decide⟩ = e1409 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_11) (congrArg (Expr.smartMul e149) derivative_149_11)).trans (by with_unfolding_all rfl)

theorem derivative_144_11 : e144.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_11) (congrArg (Expr.smartMul e121) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_145_11 : e145.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_144_11).trans (by with_unfolding_all rfl)

theorem derivative_146_11 : e146.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_11).trans (by with_unfolding_all rfl)

theorem derivative_147_11 : e147.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_11).trans (by with_unfolding_all rfl)

theorem derivative_148_11 : e148.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_11) (congrArg (Expr.smartMul e147) derivative_121_11)).trans (by with_unfolding_all rfl)

theorem derivative_151_11 : e151.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_11) (congrArg (Expr.smartMul e148) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_152_11 : e152.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_11).trans (by with_unfolding_all rfl)

theorem derivative_153_11 : e153.diff ⟨11, by decide⟩ = e1409 := (congrArg₂ Expr.smartAdd derivative_150_11 derivative_152_11).trans (by with_unfolding_all rfl)

theorem derivative_154_11 : e154.diff ⟨11, by decide⟩ = e1410 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_11).trans (by with_unfolding_all rfl)

theorem derivative_184_11 : e184.diff ⟨11, by decide⟩ = e1411 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_11).trans (by with_unfolding_all rfl)

theorem derivative_183_11 : e183.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_11) (congrArg (Expr.smartMul e148) derivative_67_11)).trans (by with_unfolding_all rfl)

theorem derivative_185_11 : e185.diff ⟨11, by decide⟩ = e1412 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_11) (congrArg (Expr.smartMul e184) derivative_183_11)).trans (by with_unfolding_all rfl)

theorem derivative_186_11 : e186.diff ⟨11, by decide⟩ = e1412 := (congrArg₂ Expr.smartAdd derivative_132_11 derivative_185_11).trans (by with_unfolding_all rfl)

theorem derivative_133_11 : e133.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_11 : e134.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_11) (congrArg (Expr.smartMul e16) derivative_133_11)).trans (by with_unfolding_all rfl)

theorem derivative_135_11 : e135.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_11) (congrArg (Expr.smartMul e134) derivative_14_11)).trans (by with_unfolding_all rfl)

theorem derivative_136_11 : e136.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_11 : e137.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_11) (congrArg (Expr.smartMul e136) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_138_11 : e138.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_11 derivative_137_11).trans (by with_unfolding_all rfl)

theorem derivative_142_11 : e142.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_11).trans (by with_unfolding_all rfl)

theorem derivative_139_11 : e139.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_11 : e140.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_11) (congrArg (Expr.smartMul e139) derivative_2_11)).trans (by with_unfolding_all rfl)

theorem derivative_141_11 : e141.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_11).trans (by with_unfolding_all rfl)

theorem derivative_143_11 : e143.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_11) (congrArg (Expr.smartMul e142) derivative_141_11)).trans (by with_unfolding_all rfl)

theorem derivative_155_11 : e155.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_11) (congrArg (Expr.smartMul e143) derivative_143_11)).trans (by with_unfolding_all rfl)

theorem derivative_156_11 : e156.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_11).trans (by with_unfolding_all rfl)

theorem derivative_157_11 : e157.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_156_11).trans (by with_unfolding_all rfl)

theorem derivative_158_11 : e158.diff ⟨11, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_11).trans (by with_unfolding_all rfl)

theorem derivative_169_11 : e169.diff ⟨11, by decide⟩ = e1414 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_11) (congrArg (Expr.smartMul e158) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_170_11 : e170.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_11) (congrArg (Expr.smartMul e143) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_171_11 : e171.diff ⟨11, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_11).trans (by with_unfolding_all rfl)

theorem derivative_172_11 : e172.diff ⟨11, by decide⟩ = e1414 := (congrArg₂ Expr.smartAdd derivative_169_11 derivative_171_11).trans (by with_unfolding_all rfl)

theorem derivative_159_11 : e159.diff ⟨11, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_11) (congrArg (Expr.smartMul e158) derivative_148_11)).trans (by with_unfolding_all rfl)

theorem derivative_160_11 : e160.diff ⟨11, by decide⟩ = e1416 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_11) (congrArg (Expr.smartMul e143) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_161_11 : e161.diff ⟨11, by decide⟩ = e1416 := (congrArg₂ Expr.smartAdd derivative_159_11 derivative_160_11).trans (by with_unfolding_all rfl)

theorem derivative_162_11 : e162.diff ⟨11, by decide⟩ = e1418 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_11) (congrArg (Expr.smartMul e161) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_163_11 : e163.diff ⟨11, by decide⟩ = e1419 := (congrArg Expr.smartNeg derivative_162_11).trans (by with_unfolding_all rfl)

theorem derivative_164_11 : e164.diff ⟨11, by decide⟩ = e1419 := (congrArg₂ Expr.smartAdd derivative_27_11 derivative_163_11).trans (by with_unfolding_all rfl)

theorem derivative_165_11 : e165.diff ⟨11, by decide⟩ = e1420 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_11).trans (by with_unfolding_all rfl)

theorem derivative_166_11 : e166.diff ⟨11, by decide⟩ = e1421 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_11) (congrArg (Expr.smartMul e158) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_167_11 : e167.diff ⟨11, by decide⟩ = e1422 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_11) (congrArg (Expr.smartMul e143) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_168_11 : e168.diff ⟨11, by decide⟩ = e1423 := (congrArg₂ Expr.smartAdd derivative_166_11 derivative_167_11).trans (by with_unfolding_all rfl)

theorem derivative_180_11 : e180.diff ⟨11, by decide⟩ = e1425 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_11) (congrArg (Expr.smartMul e172) derivative_168_11)).trans (by with_unfolding_all rfl)

theorem derivative_181_11 : e181.diff ⟨11, by decide⟩ = e1426 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_11).trans (by with_unfolding_all rfl)

theorem derivative_179_11 : e179.diff ⟨11, by decide⟩ = e1430 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_11) (congrArg (Expr.smartMul e165) derivative_154_11)).trans (by with_unfolding_all rfl)

theorem derivative_182_11 : e182.diff ⟨11, by decide⟩ = e1432 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_11) (congrArg (Expr.smartMul e181) derivative_179_11)).trans (by with_unfolding_all rfl)

theorem derivative_187_11 : e187.diff ⟨11, by decide⟩ = e1434 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_11) (congrArg (Expr.smartMul e186) derivative_182_11)).trans (by with_unfolding_all rfl)

theorem derivative_177_11 : e177.diff ⟨11, by decide⟩ = e1435 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_11).trans (by with_unfolding_all rfl)

theorem derivative_173_11 : e173.diff ⟨11, by decide⟩ = e1437 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_11) (congrArg (Expr.smartMul e158) derivative_161_11)).trans (by with_unfolding_all rfl)

theorem derivative_174_11 : e174.diff ⟨11, by decide⟩ = e1438 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_11) (congrArg (Expr.smartMul e143) derivative_165_11)).trans (by with_unfolding_all rfl)

theorem derivative_175_11 : e175.diff ⟨11, by decide⟩ = e1439 := (congrArg Expr.smartNeg derivative_174_11).trans (by with_unfolding_all rfl)

theorem derivative_176_11 : e176.diff ⟨11, by decide⟩ = e1440 := (congrArg₂ Expr.smartAdd derivative_173_11 derivative_175_11).trans (by with_unfolding_all rfl)

theorem derivative_178_11 : e178.diff ⟨11, by decide⟩ = e1442 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_11) (congrArg (Expr.smartMul e177) derivative_176_11)).trans (by with_unfolding_all rfl)

theorem derivative_188_11 : e188.diff ⟨11, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_11 : e189.diff ⟨11, by decide⟩ = e1443 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_11) (congrArg (Expr.smartMul e178) derivative_188_11)).trans (by with_unfolding_all rfl)

theorem derivative_190_11 : e190.diff ⟨11, by decide⟩ = e1444 := (congrArg₂ Expr.smartAdd derivative_187_11 derivative_189_11).trans (by with_unfolding_all rfl)

theorem derivative_9_12 : e9.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_12 : e3.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_12 : e1.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_12 : e0.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_12 : e2.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_12) (congrArg (Expr.smartMul e1) derivative_0_12)).trans (by with_unfolding_all rfl)

theorem derivative_4_12 : e4.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_12) (congrArg (Expr.smartMul e3) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_6_12 : e6.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_12).trans (by with_unfolding_all rfl)

theorem derivative_7_12 : e7.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_12).trans (by with_unfolding_all rfl)

theorem derivative_5_12 : e5.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_12).trans (by with_unfolding_all rfl)

theorem derivative_8_12 : e8.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_12) (congrArg (Expr.smartMul e7) derivative_5_12)).trans (by with_unfolding_all rfl)

theorem derivative_10_12 : e10.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_12 : e11.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_12) (congrArg (Expr.smartMul e8) derivative_10_12)).trans (by with_unfolding_all rfl)

theorem derivative_12_12 : e12.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_12 derivative_11_12).trans (by with_unfolding_all rfl)

theorem derivative_33_12 : e33.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_12 : e34.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_12) (congrArg (Expr.smartMul e33) derivative_33_12)).trans (by with_unfolding_all rfl)

theorem derivative_27_12 : e27.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_12 : e28.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_12) (congrArg (Expr.smartMul e8) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_29_12 : e29.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_28_12).trans (by with_unfolding_all rfl)

theorem derivative_30_12 : e30.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_12).trans (by with_unfolding_all rfl)

theorem derivative_31_12 : e31.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_12).trans (by with_unfolding_all rfl)

theorem derivative_32_12 : e32.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_12) (congrArg (Expr.smartMul e31) derivative_8_12)).trans (by with_unfolding_all rfl)

theorem derivative_35_12 : e35.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_12) (congrArg (Expr.smartMul e32) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_36_12 : e36.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_12).trans (by with_unfolding_all rfl)

theorem derivative_37_12 : e37.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_12 derivative_36_12).trans (by with_unfolding_all rfl)

theorem derivative_38_12 : e38.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_12).trans (by with_unfolding_all rfl)

theorem derivative_69_12 : e69.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_12).trans (by with_unfolding_all rfl)

theorem derivative_67_12 : e67.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_12 : e68.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_12) (congrArg (Expr.smartMul e32) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_70_12 : e70.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_12) (congrArg (Expr.smartMul e69) derivative_68_12)).trans (by with_unfolding_all rfl)

theorem derivative_71_12 : e71.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_12 derivative_70_12).trans (by with_unfolding_all rfl)

theorem derivative_16_12 : e16.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_12 : e15.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_12 : e17.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_12) (congrArg (Expr.smartMul e16) derivative_15_12)).trans (by with_unfolding_all rfl)

theorem derivative_13_12 : e13.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_12 : e14.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_12) (congrArg (Expr.smartMul e0) derivative_13_12)).trans (by with_unfolding_all rfl)

theorem derivative_18_12 : e18.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_12) (congrArg (Expr.smartMul e17) derivative_14_12)).trans (by with_unfolding_all rfl)

theorem derivative_19_12 : e19.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_12 : e20.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_12) (congrArg (Expr.smartMul e19) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_21_12 : e21.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_12 derivative_20_12).trans (by with_unfolding_all rfl)

theorem derivative_25_12 : e25.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_12).trans (by with_unfolding_all rfl)

theorem derivative_22_12 : e22.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_12 : e23.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_12) (congrArg (Expr.smartMul e22) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_24_12 : e24.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_12).trans (by with_unfolding_all rfl)

theorem derivative_26_12 : e26.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_12) (congrArg (Expr.smartMul e25) derivative_24_12)).trans (by with_unfolding_all rfl)

theorem derivative_39_12 : e39.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_12) (congrArg (Expr.smartMul e26) derivative_26_12)).trans (by with_unfolding_all rfl)

theorem derivative_40_12 : e40.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_12).trans (by with_unfolding_all rfl)

theorem derivative_41_12 : e41.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_40_12).trans (by with_unfolding_all rfl)

theorem derivative_42_12 : e42.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_12).trans (by with_unfolding_all rfl)

theorem derivative_53_12 : e53.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_12) (congrArg (Expr.smartMul e42) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_54_12 : e54.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_12) (congrArg (Expr.smartMul e26) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_55_12 : e55.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_12).trans (by with_unfolding_all rfl)

theorem derivative_56_12 : e56.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_12 derivative_55_12).trans (by with_unfolding_all rfl)

theorem derivative_43_12 : e43.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_12) (congrArg (Expr.smartMul e42) derivative_32_12)).trans (by with_unfolding_all rfl)

theorem derivative_44_12 : e44.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_12) (congrArg (Expr.smartMul e26) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_45_12 : e45.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_12 derivative_44_12).trans (by with_unfolding_all rfl)

theorem derivative_46_12 : e46.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_12) (congrArg (Expr.smartMul e45) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_47_12 : e47.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_12).trans (by with_unfolding_all rfl)

theorem derivative_48_12 : e48.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_47_12).trans (by with_unfolding_all rfl)

theorem derivative_49_12 : e49.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_12).trans (by with_unfolding_all rfl)

theorem derivative_50_12 : e50.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_12) (congrArg (Expr.smartMul e42) derivative_49_12)).trans (by with_unfolding_all rfl)

theorem derivative_51_12 : e51.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_12) (congrArg (Expr.smartMul e26) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_52_12 : e52.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_12 derivative_51_12).trans (by with_unfolding_all rfl)

theorem derivative_64_12 : e64.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_12) (congrArg (Expr.smartMul e56) derivative_52_12)).trans (by with_unfolding_all rfl)

theorem derivative_65_12 : e65.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_12).trans (by with_unfolding_all rfl)

theorem derivative_63_12 : e63.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_12) (congrArg (Expr.smartMul e49) derivative_38_12)).trans (by with_unfolding_all rfl)

theorem derivative_66_12 : e66.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_12) (congrArg (Expr.smartMul e65) derivative_63_12)).trans (by with_unfolding_all rfl)

theorem derivative_72_12 : e72.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_12) (congrArg (Expr.smartMul e71) derivative_66_12)).trans (by with_unfolding_all rfl)

theorem derivative_61_12 : e61.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_12).trans (by with_unfolding_all rfl)

theorem derivative_57_12 : e57.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_12) (congrArg (Expr.smartMul e42) derivative_45_12)).trans (by with_unfolding_all rfl)

theorem derivative_58_12 : e58.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_12) (congrArg (Expr.smartMul e26) derivative_49_12)).trans (by with_unfolding_all rfl)

theorem derivative_59_12 : e59.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_12).trans (by with_unfolding_all rfl)

theorem derivative_60_12 : e60.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_12 derivative_59_12).trans (by with_unfolding_all rfl)

theorem derivative_62_12 : e62.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_12) (congrArg (Expr.smartMul e61) derivative_60_12)).trans (by with_unfolding_all rfl)

theorem derivative_73_12 : e73.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_12 : e74.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_12) (congrArg (Expr.smartMul e62) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_75_12 : e75.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_12 derivative_74_12).trans (by with_unfolding_all rfl)

theorem derivative_92_12 : e92.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_12 : e93.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_12) (congrArg (Expr.smartMul e92) derivative_92_12)).trans (by with_unfolding_all rfl)

theorem derivative_87_12 : e87.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_12) (congrArg (Expr.smartMul e62) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_88_12 : e88.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_87_12).trans (by with_unfolding_all rfl)

theorem derivative_89_12 : e89.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_12).trans (by with_unfolding_all rfl)

theorem derivative_90_12 : e90.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_12).trans (by with_unfolding_all rfl)

theorem derivative_91_12 : e91.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_12) (congrArg (Expr.smartMul e90) derivative_62_12)).trans (by with_unfolding_all rfl)

theorem derivative_94_12 : e94.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_12) (congrArg (Expr.smartMul e91) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_95_12 : e95.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_12).trans (by with_unfolding_all rfl)

theorem derivative_96_12 : e96.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_12 derivative_95_12).trans (by with_unfolding_all rfl)

theorem derivative_97_12 : e97.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_12).trans (by with_unfolding_all rfl)

theorem derivative_127_12 : e127.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_12).trans (by with_unfolding_all rfl)

theorem derivative_126_12 : e126.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_12) (congrArg (Expr.smartMul e91) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_128_12 : e128.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_12) (congrArg (Expr.smartMul e127) derivative_126_12)).trans (by with_unfolding_all rfl)

theorem derivative_129_12 : e129.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_12 derivative_128_12).trans (by with_unfolding_all rfl)

theorem derivative_76_12 : e76.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_12 : e77.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_12) (congrArg (Expr.smartMul e16) derivative_76_12)).trans (by with_unfolding_all rfl)

theorem derivative_78_12 : e78.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_12) (congrArg (Expr.smartMul e77) derivative_14_12)).trans (by with_unfolding_all rfl)

theorem derivative_79_12 : e79.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_12 : e80.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_12) (congrArg (Expr.smartMul e79) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_81_12 : e81.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_12 derivative_80_12).trans (by with_unfolding_all rfl)

theorem derivative_85_12 : e85.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_12).trans (by with_unfolding_all rfl)

theorem derivative_82_12 : e82.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_12 : e83.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_12) (congrArg (Expr.smartMul e82) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_84_12 : e84.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_12).trans (by with_unfolding_all rfl)

theorem derivative_86_12 : e86.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_12) (congrArg (Expr.smartMul e85) derivative_84_12)).trans (by with_unfolding_all rfl)

theorem derivative_98_12 : e98.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_12) (congrArg (Expr.smartMul e86) derivative_86_12)).trans (by with_unfolding_all rfl)

theorem derivative_99_12 : e99.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_12).trans (by with_unfolding_all rfl)

theorem derivative_100_12 : e100.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_99_12).trans (by with_unfolding_all rfl)

theorem derivative_101_12 : e101.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_12).trans (by with_unfolding_all rfl)

theorem derivative_112_12 : e112.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_12) (congrArg (Expr.smartMul e101) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_113_12 : e113.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_12) (congrArg (Expr.smartMul e86) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_114_12 : e114.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_12).trans (by with_unfolding_all rfl)

theorem derivative_115_12 : e115.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_12 derivative_114_12).trans (by with_unfolding_all rfl)

theorem derivative_102_12 : e102.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_12) (congrArg (Expr.smartMul e101) derivative_91_12)).trans (by with_unfolding_all rfl)

theorem derivative_103_12 : e103.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_12) (congrArg (Expr.smartMul e86) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_104_12 : e104.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_12 derivative_103_12).trans (by with_unfolding_all rfl)

theorem derivative_105_12 : e105.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_12) (congrArg (Expr.smartMul e104) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_106_12 : e106.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_12).trans (by with_unfolding_all rfl)

theorem derivative_107_12 : e107.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_106_12).trans (by with_unfolding_all rfl)

theorem derivative_108_12 : e108.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_12).trans (by with_unfolding_all rfl)

theorem derivative_109_12 : e109.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_12) (congrArg (Expr.smartMul e101) derivative_108_12)).trans (by with_unfolding_all rfl)

theorem derivative_110_12 : e110.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_12) (congrArg (Expr.smartMul e86) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_111_12 : e111.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_12 derivative_110_12).trans (by with_unfolding_all rfl)

theorem derivative_123_12 : e123.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_12) (congrArg (Expr.smartMul e115) derivative_111_12)).trans (by with_unfolding_all rfl)

theorem derivative_124_12 : e124.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_12).trans (by with_unfolding_all rfl)

theorem derivative_122_12 : e122.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_12) (congrArg (Expr.smartMul e108) derivative_97_12)).trans (by with_unfolding_all rfl)

theorem derivative_125_12 : e125.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_12) (congrArg (Expr.smartMul e124) derivative_122_12)).trans (by with_unfolding_all rfl)

theorem derivative_130_12 : e130.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_12) (congrArg (Expr.smartMul e129) derivative_125_12)).trans (by with_unfolding_all rfl)

theorem derivative_120_12 : e120.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_12).trans (by with_unfolding_all rfl)

theorem derivative_116_12 : e116.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_12) (congrArg (Expr.smartMul e101) derivative_104_12)).trans (by with_unfolding_all rfl)

theorem derivative_117_12 : e117.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_12) (congrArg (Expr.smartMul e86) derivative_108_12)).trans (by with_unfolding_all rfl)

theorem derivative_118_12 : e118.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_12).trans (by with_unfolding_all rfl)

theorem derivative_119_12 : e119.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_12 derivative_118_12).trans (by with_unfolding_all rfl)

theorem derivative_121_12 : e121.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_12) (congrArg (Expr.smartMul e120) derivative_119_12)).trans (by with_unfolding_all rfl)

theorem derivative_131_12 : e131.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_12) (congrArg (Expr.smartMul e121) derivative_73_12)).trans (by with_unfolding_all rfl)

theorem derivative_132_12 : e132.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_130_12 derivative_131_12).trans (by with_unfolding_all rfl)

theorem derivative_149_12 : e149.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_12 : e150.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_12) (congrArg (Expr.smartMul e149) derivative_149_12)).trans (by with_unfolding_all rfl)

theorem derivative_144_12 : e144.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_12) (congrArg (Expr.smartMul e121) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_145_12 : e145.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_144_12).trans (by with_unfolding_all rfl)

theorem derivative_146_12 : e146.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_12).trans (by with_unfolding_all rfl)

theorem derivative_147_12 : e147.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_12).trans (by with_unfolding_all rfl)

theorem derivative_148_12 : e148.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_12) (congrArg (Expr.smartMul e147) derivative_121_12)).trans (by with_unfolding_all rfl)

theorem derivative_151_12 : e151.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_12) (congrArg (Expr.smartMul e148) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_152_12 : e152.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_12).trans (by with_unfolding_all rfl)

theorem derivative_153_12 : e153.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_12 derivative_152_12).trans (by with_unfolding_all rfl)

theorem derivative_154_12 : e154.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_12).trans (by with_unfolding_all rfl)

theorem derivative_184_12 : e184.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_12).trans (by with_unfolding_all rfl)

theorem derivative_183_12 : e183.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_12) (congrArg (Expr.smartMul e148) derivative_67_12)).trans (by with_unfolding_all rfl)

theorem derivative_185_12 : e185.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_12) (congrArg (Expr.smartMul e184) derivative_183_12)).trans (by with_unfolding_all rfl)

theorem derivative_186_12 : e186.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_132_12 derivative_185_12).trans (by with_unfolding_all rfl)

theorem derivative_133_12 : e133.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_12 : e134.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_12) (congrArg (Expr.smartMul e16) derivative_133_12)).trans (by with_unfolding_all rfl)

theorem derivative_135_12 : e135.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_12) (congrArg (Expr.smartMul e134) derivative_14_12)).trans (by with_unfolding_all rfl)

theorem derivative_136_12 : e136.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_12 : e137.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_12) (congrArg (Expr.smartMul e136) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_138_12 : e138.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_12 derivative_137_12).trans (by with_unfolding_all rfl)

theorem derivative_142_12 : e142.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_12).trans (by with_unfolding_all rfl)

theorem derivative_139_12 : e139.diff ⟨12, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_12 : e140.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_12) (congrArg (Expr.smartMul e139) derivative_2_12)).trans (by with_unfolding_all rfl)

theorem derivative_141_12 : e141.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_12).trans (by with_unfolding_all rfl)

theorem derivative_143_12 : e143.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_12) (congrArg (Expr.smartMul e142) derivative_141_12)).trans (by with_unfolding_all rfl)

theorem derivative_155_12 : e155.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_12) (congrArg (Expr.smartMul e143) derivative_143_12)).trans (by with_unfolding_all rfl)

theorem derivative_156_12 : e156.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_12).trans (by with_unfolding_all rfl)

theorem derivative_157_12 : e157.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_156_12).trans (by with_unfolding_all rfl)

theorem derivative_158_12 : e158.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_12).trans (by with_unfolding_all rfl)

theorem derivative_169_12 : e169.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_12) (congrArg (Expr.smartMul e158) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_170_12 : e170.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_12) (congrArg (Expr.smartMul e143) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_171_12 : e171.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_12).trans (by with_unfolding_all rfl)

theorem derivative_172_12 : e172.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_169_12 derivative_171_12).trans (by with_unfolding_all rfl)

theorem derivative_159_12 : e159.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_12) (congrArg (Expr.smartMul e158) derivative_148_12)).trans (by with_unfolding_all rfl)

theorem derivative_160_12 : e160.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_12) (congrArg (Expr.smartMul e143) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_161_12 : e161.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_159_12 derivative_160_12).trans (by with_unfolding_all rfl)

theorem derivative_162_12 : e162.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_12) (congrArg (Expr.smartMul e161) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_163_12 : e163.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_162_12).trans (by with_unfolding_all rfl)

theorem derivative_164_12 : e164.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_12 derivative_163_12).trans (by with_unfolding_all rfl)

theorem derivative_165_12 : e165.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_12).trans (by with_unfolding_all rfl)

theorem derivative_166_12 : e166.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_12) (congrArg (Expr.smartMul e158) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_167_12 : e167.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_12) (congrArg (Expr.smartMul e143) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_168_12 : e168.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_166_12 derivative_167_12).trans (by with_unfolding_all rfl)

theorem derivative_180_12 : e180.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_12) (congrArg (Expr.smartMul e172) derivative_168_12)).trans (by with_unfolding_all rfl)

theorem derivative_181_12 : e181.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_12).trans (by with_unfolding_all rfl)

theorem derivative_179_12 : e179.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_12) (congrArg (Expr.smartMul e165) derivative_154_12)).trans (by with_unfolding_all rfl)

theorem derivative_182_12 : e182.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_12) (congrArg (Expr.smartMul e181) derivative_179_12)).trans (by with_unfolding_all rfl)

theorem derivative_187_12 : e187.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_12) (congrArg (Expr.smartMul e186) derivative_182_12)).trans (by with_unfolding_all rfl)

theorem derivative_177_12 : e177.diff ⟨12, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_12).trans (by with_unfolding_all rfl)

theorem derivative_173_12 : e173.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_12) (congrArg (Expr.smartMul e158) derivative_161_12)).trans (by with_unfolding_all rfl)

theorem derivative_174_12 : e174.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_12) (congrArg (Expr.smartMul e143) derivative_165_12)).trans (by with_unfolding_all rfl)

theorem derivative_175_12 : e175.diff ⟨12, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_174_12).trans (by with_unfolding_all rfl)

theorem derivative_176_12 : e176.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_173_12 derivative_175_12).trans (by with_unfolding_all rfl)

theorem derivative_178_12 : e178.diff ⟨12, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_12) (congrArg (Expr.smartMul e177) derivative_176_12)).trans (by with_unfolding_all rfl)

theorem derivative_188_12 : e188.diff ⟨12, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_189_12 : e189.diff ⟨12, by decide⟩ = e178 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_12) (congrArg (Expr.smartMul e178) derivative_188_12)).trans (by with_unfolding_all rfl)

theorem derivative_190_12 : e190.diff ⟨12, by decide⟩ = e178 := (congrArg₂ Expr.smartAdd derivative_187_12 derivative_189_12).trans (by with_unfolding_all rfl)

theorem derivative_9_13 : e9.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_13 : e3.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_13 : e1.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_13 : e0.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_13 : e2.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_13) (congrArg (Expr.smartMul e1) derivative_0_13)).trans (by with_unfolding_all rfl)

theorem derivative_4_13 : e4.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_13) (congrArg (Expr.smartMul e3) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_6_13 : e6.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_13).trans (by with_unfolding_all rfl)

theorem derivative_7_13 : e7.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_13).trans (by with_unfolding_all rfl)

theorem derivative_5_13 : e5.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_13).trans (by with_unfolding_all rfl)

theorem derivative_8_13 : e8.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_13) (congrArg (Expr.smartMul e7) derivative_5_13)).trans (by with_unfolding_all rfl)

theorem derivative_10_13 : e10.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_13 : e11.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_13) (congrArg (Expr.smartMul e8) derivative_10_13)).trans (by with_unfolding_all rfl)

theorem derivative_12_13 : e12.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_13 derivative_11_13).trans (by with_unfolding_all rfl)

theorem derivative_33_13 : e33.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_13 : e34.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_13) (congrArg (Expr.smartMul e33) derivative_33_13)).trans (by with_unfolding_all rfl)

theorem derivative_27_13 : e27.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_13 : e28.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_13) (congrArg (Expr.smartMul e8) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_29_13 : e29.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_28_13).trans (by with_unfolding_all rfl)

theorem derivative_30_13 : e30.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_13).trans (by with_unfolding_all rfl)

theorem derivative_31_13 : e31.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_13).trans (by with_unfolding_all rfl)

theorem derivative_32_13 : e32.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_13) (congrArg (Expr.smartMul e31) derivative_8_13)).trans (by with_unfolding_all rfl)

theorem derivative_35_13 : e35.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_13) (congrArg (Expr.smartMul e32) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_36_13 : e36.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_13).trans (by with_unfolding_all rfl)

theorem derivative_37_13 : e37.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_13 derivative_36_13).trans (by with_unfolding_all rfl)

theorem derivative_38_13 : e38.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_13).trans (by with_unfolding_all rfl)

theorem derivative_69_13 : e69.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_13).trans (by with_unfolding_all rfl)

theorem derivative_67_13 : e67.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_13 : e68.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_13) (congrArg (Expr.smartMul e32) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_70_13 : e70.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_13) (congrArg (Expr.smartMul e69) derivative_68_13)).trans (by with_unfolding_all rfl)

theorem derivative_71_13 : e71.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_13 derivative_70_13).trans (by with_unfolding_all rfl)

theorem derivative_16_13 : e16.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_13 : e15.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_13 : e17.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_13) (congrArg (Expr.smartMul e16) derivative_15_13)).trans (by with_unfolding_all rfl)

theorem derivative_13_13 : e13.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_13 : e14.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_13) (congrArg (Expr.smartMul e0) derivative_13_13)).trans (by with_unfolding_all rfl)

theorem derivative_18_13 : e18.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_13) (congrArg (Expr.smartMul e17) derivative_14_13)).trans (by with_unfolding_all rfl)

theorem derivative_19_13 : e19.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_13 : e20.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_13) (congrArg (Expr.smartMul e19) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_21_13 : e21.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_13 derivative_20_13).trans (by with_unfolding_all rfl)

theorem derivative_25_13 : e25.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_13).trans (by with_unfolding_all rfl)

theorem derivative_22_13 : e22.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_13 : e23.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_13) (congrArg (Expr.smartMul e22) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_24_13 : e24.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_13).trans (by with_unfolding_all rfl)

theorem derivative_26_13 : e26.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_13) (congrArg (Expr.smartMul e25) derivative_24_13)).trans (by with_unfolding_all rfl)

theorem derivative_39_13 : e39.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_13) (congrArg (Expr.smartMul e26) derivative_26_13)).trans (by with_unfolding_all rfl)

theorem derivative_40_13 : e40.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_13).trans (by with_unfolding_all rfl)

theorem derivative_41_13 : e41.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_40_13).trans (by with_unfolding_all rfl)

theorem derivative_42_13 : e42.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_13).trans (by with_unfolding_all rfl)

theorem derivative_53_13 : e53.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_13) (congrArg (Expr.smartMul e42) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_54_13 : e54.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_13) (congrArg (Expr.smartMul e26) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_55_13 : e55.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_13).trans (by with_unfolding_all rfl)

theorem derivative_56_13 : e56.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_13 derivative_55_13).trans (by with_unfolding_all rfl)

theorem derivative_43_13 : e43.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_13) (congrArg (Expr.smartMul e42) derivative_32_13)).trans (by with_unfolding_all rfl)

theorem derivative_44_13 : e44.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_13) (congrArg (Expr.smartMul e26) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_45_13 : e45.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_13 derivative_44_13).trans (by with_unfolding_all rfl)

theorem derivative_46_13 : e46.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_13) (congrArg (Expr.smartMul e45) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_47_13 : e47.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_13).trans (by with_unfolding_all rfl)

theorem derivative_48_13 : e48.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_47_13).trans (by with_unfolding_all rfl)

theorem derivative_49_13 : e49.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_13).trans (by with_unfolding_all rfl)

theorem derivative_50_13 : e50.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_13) (congrArg (Expr.smartMul e42) derivative_49_13)).trans (by with_unfolding_all rfl)

theorem derivative_51_13 : e51.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_13) (congrArg (Expr.smartMul e26) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_52_13 : e52.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_13 derivative_51_13).trans (by with_unfolding_all rfl)

theorem derivative_64_13 : e64.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_13) (congrArg (Expr.smartMul e56) derivative_52_13)).trans (by with_unfolding_all rfl)

theorem derivative_65_13 : e65.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_13).trans (by with_unfolding_all rfl)

theorem derivative_63_13 : e63.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_13) (congrArg (Expr.smartMul e49) derivative_38_13)).trans (by with_unfolding_all rfl)

theorem derivative_66_13 : e66.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_13) (congrArg (Expr.smartMul e65) derivative_63_13)).trans (by with_unfolding_all rfl)

theorem derivative_72_13 : e72.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_13) (congrArg (Expr.smartMul e71) derivative_66_13)).trans (by with_unfolding_all rfl)

theorem derivative_61_13 : e61.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_13).trans (by with_unfolding_all rfl)

theorem derivative_57_13 : e57.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_13) (congrArg (Expr.smartMul e42) derivative_45_13)).trans (by with_unfolding_all rfl)

theorem derivative_58_13 : e58.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_13) (congrArg (Expr.smartMul e26) derivative_49_13)).trans (by with_unfolding_all rfl)

theorem derivative_59_13 : e59.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_13).trans (by with_unfolding_all rfl)

theorem derivative_60_13 : e60.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_13 derivative_59_13).trans (by with_unfolding_all rfl)

theorem derivative_62_13 : e62.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_13) (congrArg (Expr.smartMul e61) derivative_60_13)).trans (by with_unfolding_all rfl)

theorem derivative_73_13 : e73.diff ⟨13, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_74_13 : e74.diff ⟨13, by decide⟩ = e62 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_13) (congrArg (Expr.smartMul e62) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_75_13 : e75.diff ⟨13, by decide⟩ = e62 := (congrArg₂ Expr.smartAdd derivative_72_13 derivative_74_13).trans (by with_unfolding_all rfl)

theorem derivative_92_13 : e92.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_13 : e93.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_13) (congrArg (Expr.smartMul e92) derivative_92_13)).trans (by with_unfolding_all rfl)

theorem derivative_87_13 : e87.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_13) (congrArg (Expr.smartMul e62) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_88_13 : e88.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_87_13).trans (by with_unfolding_all rfl)

theorem derivative_89_13 : e89.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_13).trans (by with_unfolding_all rfl)

theorem derivative_90_13 : e90.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_13).trans (by with_unfolding_all rfl)

theorem derivative_91_13 : e91.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_13) (congrArg (Expr.smartMul e90) derivative_62_13)).trans (by with_unfolding_all rfl)

theorem derivative_94_13 : e94.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_13) (congrArg (Expr.smartMul e91) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_95_13 : e95.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_13).trans (by with_unfolding_all rfl)

theorem derivative_96_13 : e96.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_13 derivative_95_13).trans (by with_unfolding_all rfl)

theorem derivative_97_13 : e97.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_13).trans (by with_unfolding_all rfl)

theorem derivative_127_13 : e127.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_13).trans (by with_unfolding_all rfl)

theorem derivative_126_13 : e126.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_13) (congrArg (Expr.smartMul e91) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_128_13 : e128.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_13) (congrArg (Expr.smartMul e127) derivative_126_13)).trans (by with_unfolding_all rfl)

theorem derivative_129_13 : e129.diff ⟨13, by decide⟩ = e62 := (congrArg₂ Expr.smartAdd derivative_75_13 derivative_128_13).trans (by with_unfolding_all rfl)

theorem derivative_76_13 : e76.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_13 : e77.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_13) (congrArg (Expr.smartMul e16) derivative_76_13)).trans (by with_unfolding_all rfl)

theorem derivative_78_13 : e78.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_13) (congrArg (Expr.smartMul e77) derivative_14_13)).trans (by with_unfolding_all rfl)

theorem derivative_79_13 : e79.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_13 : e80.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_13) (congrArg (Expr.smartMul e79) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_81_13 : e81.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_13 derivative_80_13).trans (by with_unfolding_all rfl)

theorem derivative_85_13 : e85.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_13).trans (by with_unfolding_all rfl)

theorem derivative_82_13 : e82.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_13 : e83.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_13) (congrArg (Expr.smartMul e82) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_84_13 : e84.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_13).trans (by with_unfolding_all rfl)

theorem derivative_86_13 : e86.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_13) (congrArg (Expr.smartMul e85) derivative_84_13)).trans (by with_unfolding_all rfl)

theorem derivative_98_13 : e98.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_13) (congrArg (Expr.smartMul e86) derivative_86_13)).trans (by with_unfolding_all rfl)

theorem derivative_99_13 : e99.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_13).trans (by with_unfolding_all rfl)

theorem derivative_100_13 : e100.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_99_13).trans (by with_unfolding_all rfl)

theorem derivative_101_13 : e101.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_13).trans (by with_unfolding_all rfl)

theorem derivative_112_13 : e112.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_13) (congrArg (Expr.smartMul e101) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_113_13 : e113.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_13) (congrArg (Expr.smartMul e86) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_114_13 : e114.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_13).trans (by with_unfolding_all rfl)

theorem derivative_115_13 : e115.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_13 derivative_114_13).trans (by with_unfolding_all rfl)

theorem derivative_102_13 : e102.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_13) (congrArg (Expr.smartMul e101) derivative_91_13)).trans (by with_unfolding_all rfl)

theorem derivative_103_13 : e103.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_13) (congrArg (Expr.smartMul e86) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_104_13 : e104.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_13 derivative_103_13).trans (by with_unfolding_all rfl)

theorem derivative_105_13 : e105.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_13) (congrArg (Expr.smartMul e104) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_106_13 : e106.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_13).trans (by with_unfolding_all rfl)

theorem derivative_107_13 : e107.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_106_13).trans (by with_unfolding_all rfl)

theorem derivative_108_13 : e108.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_13).trans (by with_unfolding_all rfl)

theorem derivative_109_13 : e109.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_13) (congrArg (Expr.smartMul e101) derivative_108_13)).trans (by with_unfolding_all rfl)

theorem derivative_110_13 : e110.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_13) (congrArg (Expr.smartMul e86) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_111_13 : e111.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_13 derivative_110_13).trans (by with_unfolding_all rfl)

theorem derivative_123_13 : e123.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_13) (congrArg (Expr.smartMul e115) derivative_111_13)).trans (by with_unfolding_all rfl)

theorem derivative_124_13 : e124.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_13).trans (by with_unfolding_all rfl)

theorem derivative_122_13 : e122.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_13) (congrArg (Expr.smartMul e108) derivative_97_13)).trans (by with_unfolding_all rfl)

theorem derivative_125_13 : e125.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_13) (congrArg (Expr.smartMul e124) derivative_122_13)).trans (by with_unfolding_all rfl)

theorem derivative_130_13 : e130.diff ⟨13, by decide⟩ = e1445 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_13) (congrArg (Expr.smartMul e129) derivative_125_13)).trans (by with_unfolding_all rfl)

theorem derivative_120_13 : e120.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_13).trans (by with_unfolding_all rfl)

theorem derivative_116_13 : e116.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_13) (congrArg (Expr.smartMul e101) derivative_104_13)).trans (by with_unfolding_all rfl)

theorem derivative_117_13 : e117.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_13) (congrArg (Expr.smartMul e86) derivative_108_13)).trans (by with_unfolding_all rfl)

theorem derivative_118_13 : e118.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_13).trans (by with_unfolding_all rfl)

theorem derivative_119_13 : e119.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_13 derivative_118_13).trans (by with_unfolding_all rfl)

theorem derivative_121_13 : e121.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_13) (congrArg (Expr.smartMul e120) derivative_119_13)).trans (by with_unfolding_all rfl)

theorem derivative_131_13 : e131.diff ⟨13, by decide⟩ = e121 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_13) (congrArg (Expr.smartMul e121) derivative_73_13)).trans (by with_unfolding_all rfl)

theorem derivative_132_13 : e132.diff ⟨13, by decide⟩ = e1446 := (congrArg₂ Expr.smartAdd derivative_130_13 derivative_131_13).trans (by with_unfolding_all rfl)

theorem derivative_149_13 : e149.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_13 : e150.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_13) (congrArg (Expr.smartMul e149) derivative_149_13)).trans (by with_unfolding_all rfl)

theorem derivative_144_13 : e144.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_13) (congrArg (Expr.smartMul e121) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_145_13 : e145.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_144_13).trans (by with_unfolding_all rfl)

theorem derivative_146_13 : e146.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_13).trans (by with_unfolding_all rfl)

theorem derivative_147_13 : e147.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_13).trans (by with_unfolding_all rfl)

theorem derivative_148_13 : e148.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_13) (congrArg (Expr.smartMul e147) derivative_121_13)).trans (by with_unfolding_all rfl)

theorem derivative_151_13 : e151.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_13) (congrArg (Expr.smartMul e148) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_152_13 : e152.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_13).trans (by with_unfolding_all rfl)

theorem derivative_153_13 : e153.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_13 derivative_152_13).trans (by with_unfolding_all rfl)

theorem derivative_154_13 : e154.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_13).trans (by with_unfolding_all rfl)

theorem derivative_184_13 : e184.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_13).trans (by with_unfolding_all rfl)

theorem derivative_183_13 : e183.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_13) (congrArg (Expr.smartMul e148) derivative_67_13)).trans (by with_unfolding_all rfl)

theorem derivative_185_13 : e185.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_13) (congrArg (Expr.smartMul e184) derivative_183_13)).trans (by with_unfolding_all rfl)

theorem derivative_186_13 : e186.diff ⟨13, by decide⟩ = e1446 := (congrArg₂ Expr.smartAdd derivative_132_13 derivative_185_13).trans (by with_unfolding_all rfl)

theorem derivative_133_13 : e133.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_13 : e134.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_13) (congrArg (Expr.smartMul e16) derivative_133_13)).trans (by with_unfolding_all rfl)

theorem derivative_135_13 : e135.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_13) (congrArg (Expr.smartMul e134) derivative_14_13)).trans (by with_unfolding_all rfl)

theorem derivative_136_13 : e136.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_13 : e137.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_13) (congrArg (Expr.smartMul e136) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_138_13 : e138.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_13 derivative_137_13).trans (by with_unfolding_all rfl)

theorem derivative_142_13 : e142.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_13).trans (by with_unfolding_all rfl)

theorem derivative_139_13 : e139.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_13 : e140.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_13) (congrArg (Expr.smartMul e139) derivative_2_13)).trans (by with_unfolding_all rfl)

theorem derivative_141_13 : e141.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_13).trans (by with_unfolding_all rfl)

theorem derivative_143_13 : e143.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_13) (congrArg (Expr.smartMul e142) derivative_141_13)).trans (by with_unfolding_all rfl)

theorem derivative_155_13 : e155.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_13) (congrArg (Expr.smartMul e143) derivative_143_13)).trans (by with_unfolding_all rfl)

theorem derivative_156_13 : e156.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_13).trans (by with_unfolding_all rfl)

theorem derivative_157_13 : e157.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_156_13).trans (by with_unfolding_all rfl)

theorem derivative_158_13 : e158.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_13).trans (by with_unfolding_all rfl)

theorem derivative_169_13 : e169.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_13) (congrArg (Expr.smartMul e158) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_170_13 : e170.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_13) (congrArg (Expr.smartMul e143) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_171_13 : e171.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_13).trans (by with_unfolding_all rfl)

theorem derivative_172_13 : e172.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_169_13 derivative_171_13).trans (by with_unfolding_all rfl)

theorem derivative_159_13 : e159.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_13) (congrArg (Expr.smartMul e158) derivative_148_13)).trans (by with_unfolding_all rfl)

theorem derivative_160_13 : e160.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_13) (congrArg (Expr.smartMul e143) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_161_13 : e161.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_159_13 derivative_160_13).trans (by with_unfolding_all rfl)

theorem derivative_162_13 : e162.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_13) (congrArg (Expr.smartMul e161) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_163_13 : e163.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_162_13).trans (by with_unfolding_all rfl)

theorem derivative_164_13 : e164.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_13 derivative_163_13).trans (by with_unfolding_all rfl)

theorem derivative_165_13 : e165.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_13).trans (by with_unfolding_all rfl)

theorem derivative_166_13 : e166.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_13) (congrArg (Expr.smartMul e158) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_167_13 : e167.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_13) (congrArg (Expr.smartMul e143) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_168_13 : e168.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_166_13 derivative_167_13).trans (by with_unfolding_all rfl)

theorem derivative_180_13 : e180.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_13) (congrArg (Expr.smartMul e172) derivative_168_13)).trans (by with_unfolding_all rfl)

theorem derivative_181_13 : e181.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_13).trans (by with_unfolding_all rfl)

theorem derivative_179_13 : e179.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_13) (congrArg (Expr.smartMul e165) derivative_154_13)).trans (by with_unfolding_all rfl)

theorem derivative_182_13 : e182.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_13) (congrArg (Expr.smartMul e181) derivative_179_13)).trans (by with_unfolding_all rfl)

theorem derivative_187_13 : e187.diff ⟨13, by decide⟩ = e1447 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_13) (congrArg (Expr.smartMul e186) derivative_182_13)).trans (by with_unfolding_all rfl)

theorem derivative_177_13 : e177.diff ⟨13, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_13).trans (by with_unfolding_all rfl)

theorem derivative_173_13 : e173.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_13) (congrArg (Expr.smartMul e158) derivative_161_13)).trans (by with_unfolding_all rfl)

theorem derivative_174_13 : e174.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_13) (congrArg (Expr.smartMul e143) derivative_165_13)).trans (by with_unfolding_all rfl)

theorem derivative_175_13 : e175.diff ⟨13, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_174_13).trans (by with_unfolding_all rfl)

theorem derivative_176_13 : e176.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_173_13 derivative_175_13).trans (by with_unfolding_all rfl)

theorem derivative_178_13 : e178.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_13) (congrArg (Expr.smartMul e177) derivative_176_13)).trans (by with_unfolding_all rfl)

theorem derivative_188_13 : e188.diff ⟨13, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_13 : e189.diff ⟨13, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_13) (congrArg (Expr.smartMul e178) derivative_188_13)).trans (by with_unfolding_all rfl)

theorem derivative_190_13 : e190.diff ⟨13, by decide⟩ = e1447 := (congrArg₂ Expr.smartAdd derivative_187_13 derivative_189_13).trans (by with_unfolding_all rfl)

theorem derivative_9_14 : e9.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_14 : e3.diff ⟨14, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_1_14 : e1.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_14 : e0.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_14 : e2.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_14) (congrArg (Expr.smartMul e1) derivative_0_14)).trans (by with_unfolding_all rfl)

theorem derivative_4_14 : e4.diff ⟨14, by decide⟩ = e2 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_14) (congrArg (Expr.smartMul e3) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_6_14 : e6.diff ⟨14, by decide⟩ = e1448 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_14).trans (by with_unfolding_all rfl)

theorem derivative_7_14 : e7.diff ⟨14, by decide⟩ = e1449 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_14).trans (by with_unfolding_all rfl)

theorem derivative_5_14 : e5.diff ⟨14, by decide⟩ = e1451 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_14).trans (by with_unfolding_all rfl)

theorem derivative_8_14 : e8.diff ⟨14, by decide⟩ = e1453 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_14) (congrArg (Expr.smartMul e7) derivative_5_14)).trans (by with_unfolding_all rfl)

theorem derivative_10_14 : e10.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_14 : e11.diff ⟨14, by decide⟩ = e1454 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_14) (congrArg (Expr.smartMul e8) derivative_10_14)).trans (by with_unfolding_all rfl)

theorem derivative_12_14 : e12.diff ⟨14, by decide⟩ = e1454 := (congrArg₂ Expr.smartAdd derivative_9_14 derivative_11_14).trans (by with_unfolding_all rfl)

theorem derivative_33_14 : e33.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_14 : e34.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_14) (congrArg (Expr.smartMul e33) derivative_33_14)).trans (by with_unfolding_all rfl)

theorem derivative_27_14 : e27.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_14 : e28.diff ⟨14, by decide⟩ = e1456 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_14) (congrArg (Expr.smartMul e8) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_29_14 : e29.diff ⟨14, by decide⟩ = e1456 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_28_14).trans (by with_unfolding_all rfl)

theorem derivative_30_14 : e30.diff ⟨14, by decide⟩ = e1457 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_14).trans (by with_unfolding_all rfl)

theorem derivative_31_14 : e31.diff ⟨14, by decide⟩ = e1458 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_14).trans (by with_unfolding_all rfl)

theorem derivative_32_14 : e32.diff ⟨14, by decide⟩ = e1461 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_14) (congrArg (Expr.smartMul e31) derivative_8_14)).trans (by with_unfolding_all rfl)

theorem derivative_35_14 : e35.diff ⟨14, by decide⟩ = e1463 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_14) (congrArg (Expr.smartMul e32) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_36_14 : e36.diff ⟨14, by decide⟩ = e1464 := (congrArg Expr.smartNeg derivative_35_14).trans (by with_unfolding_all rfl)

theorem derivative_37_14 : e37.diff ⟨14, by decide⟩ = e1464 := (congrArg₂ Expr.smartAdd derivative_34_14 derivative_36_14).trans (by with_unfolding_all rfl)

theorem derivative_38_14 : e38.diff ⟨14, by decide⟩ = e1465 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_14).trans (by with_unfolding_all rfl)

theorem derivative_69_14 : e69.diff ⟨14, by decide⟩ = e1466 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_14).trans (by with_unfolding_all rfl)

theorem derivative_67_14 : e67.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_14 : e68.diff ⟨14, by decide⟩ = e1468 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_14) (congrArg (Expr.smartMul e32) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_70_14 : e70.diff ⟨14, by decide⟩ = e1470 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_14) (congrArg (Expr.smartMul e69) derivative_68_14)).trans (by with_unfolding_all rfl)

theorem derivative_71_14 : e71.diff ⟨14, by decide⟩ = e1471 := (congrArg₂ Expr.smartAdd derivative_12_14 derivative_70_14).trans (by with_unfolding_all rfl)

theorem derivative_16_14 : e16.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_14 : e15.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_14 : e17.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_14) (congrArg (Expr.smartMul e16) derivative_15_14)).trans (by with_unfolding_all rfl)

theorem derivative_13_14 : e13.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_14 : e14.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_14) (congrArg (Expr.smartMul e0) derivative_13_14)).trans (by with_unfolding_all rfl)

theorem derivative_18_14 : e18.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_14) (congrArg (Expr.smartMul e17) derivative_14_14)).trans (by with_unfolding_all rfl)

theorem derivative_19_14 : e19.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_14 : e20.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_14) (congrArg (Expr.smartMul e19) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_21_14 : e21.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_14 derivative_20_14).trans (by with_unfolding_all rfl)

theorem derivative_25_14 : e25.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_14).trans (by with_unfolding_all rfl)

theorem derivative_22_14 : e22.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_14 : e23.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_14) (congrArg (Expr.smartMul e22) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_24_14 : e24.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_14).trans (by with_unfolding_all rfl)

theorem derivative_26_14 : e26.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_14) (congrArg (Expr.smartMul e25) derivative_24_14)).trans (by with_unfolding_all rfl)

theorem derivative_39_14 : e39.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_14) (congrArg (Expr.smartMul e26) derivative_26_14)).trans (by with_unfolding_all rfl)

theorem derivative_40_14 : e40.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_14).trans (by with_unfolding_all rfl)

theorem derivative_41_14 : e41.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_40_14).trans (by with_unfolding_all rfl)

theorem derivative_42_14 : e42.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_14).trans (by with_unfolding_all rfl)

theorem derivative_53_14 : e53.diff ⟨14, by decide⟩ = e1473 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_14) (congrArg (Expr.smartMul e42) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_54_14 : e54.diff ⟨14, by decide⟩ = e1474 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_14) (congrArg (Expr.smartMul e26) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_55_14 : e55.diff ⟨14, by decide⟩ = e1475 := (congrArg Expr.smartNeg derivative_54_14).trans (by with_unfolding_all rfl)

theorem derivative_56_14 : e56.diff ⟨14, by decide⟩ = e1476 := (congrArg₂ Expr.smartAdd derivative_53_14 derivative_55_14).trans (by with_unfolding_all rfl)

theorem derivative_43_14 : e43.diff ⟨14, by decide⟩ = e1478 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_14) (congrArg (Expr.smartMul e42) derivative_32_14)).trans (by with_unfolding_all rfl)

theorem derivative_44_14 : e44.diff ⟨14, by decide⟩ = e1479 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_14) (congrArg (Expr.smartMul e26) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_45_14 : e45.diff ⟨14, by decide⟩ = e1480 := (congrArg₂ Expr.smartAdd derivative_43_14 derivative_44_14).trans (by with_unfolding_all rfl)

theorem derivative_46_14 : e46.diff ⟨14, by decide⟩ = e1482 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_14) (congrArg (Expr.smartMul e45) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_47_14 : e47.diff ⟨14, by decide⟩ = e1483 := (congrArg Expr.smartNeg derivative_46_14).trans (by with_unfolding_all rfl)

theorem derivative_48_14 : e48.diff ⟨14, by decide⟩ = e1483 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_47_14).trans (by with_unfolding_all rfl)

theorem derivative_49_14 : e49.diff ⟨14, by decide⟩ = e1484 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_14).trans (by with_unfolding_all rfl)

theorem derivative_50_14 : e50.diff ⟨14, by decide⟩ = e1485 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_14) (congrArg (Expr.smartMul e42) derivative_49_14)).trans (by with_unfolding_all rfl)

theorem derivative_51_14 : e51.diff ⟨14, by decide⟩ = e1486 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_14) (congrArg (Expr.smartMul e26) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_52_14 : e52.diff ⟨14, by decide⟩ = e1487 := (congrArg₂ Expr.smartAdd derivative_50_14 derivative_51_14).trans (by with_unfolding_all rfl)

theorem derivative_64_14 : e64.diff ⟨14, by decide⟩ = e1489 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_14) (congrArg (Expr.smartMul e56) derivative_52_14)).trans (by with_unfolding_all rfl)

theorem derivative_65_14 : e65.diff ⟨14, by decide⟩ = e1490 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_14).trans (by with_unfolding_all rfl)

theorem derivative_63_14 : e63.diff ⟨14, by decide⟩ = e1494 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_14) (congrArg (Expr.smartMul e49) derivative_38_14)).trans (by with_unfolding_all rfl)

theorem derivative_66_14 : e66.diff ⟨14, by decide⟩ = e1496 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_14) (congrArg (Expr.smartMul e65) derivative_63_14)).trans (by with_unfolding_all rfl)

theorem derivative_72_14 : e72.diff ⟨14, by decide⟩ = e1498 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_14) (congrArg (Expr.smartMul e71) derivative_66_14)).trans (by with_unfolding_all rfl)

theorem derivative_61_14 : e61.diff ⟨14, by decide⟩ = e1499 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_14).trans (by with_unfolding_all rfl)

theorem derivative_57_14 : e57.diff ⟨14, by decide⟩ = e1501 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_14) (congrArg (Expr.smartMul e42) derivative_45_14)).trans (by with_unfolding_all rfl)

theorem derivative_58_14 : e58.diff ⟨14, by decide⟩ = e1502 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_14) (congrArg (Expr.smartMul e26) derivative_49_14)).trans (by with_unfolding_all rfl)

theorem derivative_59_14 : e59.diff ⟨14, by decide⟩ = e1503 := (congrArg Expr.smartNeg derivative_58_14).trans (by with_unfolding_all rfl)

theorem derivative_60_14 : e60.diff ⟨14, by decide⟩ = e1504 := (congrArg₂ Expr.smartAdd derivative_57_14 derivative_59_14).trans (by with_unfolding_all rfl)

theorem derivative_62_14 : e62.diff ⟨14, by decide⟩ = e1506 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_14) (congrArg (Expr.smartMul e61) derivative_60_14)).trans (by with_unfolding_all rfl)

theorem derivative_73_14 : e73.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_14 : e74.diff ⟨14, by decide⟩ = e1507 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_14) (congrArg (Expr.smartMul e62) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_75_14 : e75.diff ⟨14, by decide⟩ = e1508 := (congrArg₂ Expr.smartAdd derivative_72_14 derivative_74_14).trans (by with_unfolding_all rfl)

theorem derivative_92_14 : e92.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_14 : e93.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_14) (congrArg (Expr.smartMul e92) derivative_92_14)).trans (by with_unfolding_all rfl)

theorem derivative_87_14 : e87.diff ⟨14, by decide⟩ = e1510 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_14) (congrArg (Expr.smartMul e62) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_88_14 : e88.diff ⟨14, by decide⟩ = e1510 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_87_14).trans (by with_unfolding_all rfl)

theorem derivative_89_14 : e89.diff ⟨14, by decide⟩ = e1511 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_14).trans (by with_unfolding_all rfl)

theorem derivative_90_14 : e90.diff ⟨14, by decide⟩ = e1512 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_14).trans (by with_unfolding_all rfl)

theorem derivative_91_14 : e91.diff ⟨14, by decide⟩ = e1515 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_14) (congrArg (Expr.smartMul e90) derivative_62_14)).trans (by with_unfolding_all rfl)

theorem derivative_94_14 : e94.diff ⟨14, by decide⟩ = e1517 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_14) (congrArg (Expr.smartMul e91) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_95_14 : e95.diff ⟨14, by decide⟩ = e1518 := (congrArg Expr.smartNeg derivative_94_14).trans (by with_unfolding_all rfl)

theorem derivative_96_14 : e96.diff ⟨14, by decide⟩ = e1518 := (congrArg₂ Expr.smartAdd derivative_93_14 derivative_95_14).trans (by with_unfolding_all rfl)

theorem derivative_97_14 : e97.diff ⟨14, by decide⟩ = e1519 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_14).trans (by with_unfolding_all rfl)

theorem derivative_127_14 : e127.diff ⟨14, by decide⟩ = e1520 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_14).trans (by with_unfolding_all rfl)

theorem derivative_126_14 : e126.diff ⟨14, by decide⟩ = e1522 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_14) (congrArg (Expr.smartMul e91) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_128_14 : e128.diff ⟨14, by decide⟩ = e1524 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_14) (congrArg (Expr.smartMul e127) derivative_126_14)).trans (by with_unfolding_all rfl)

theorem derivative_129_14 : e129.diff ⟨14, by decide⟩ = e1525 := (congrArg₂ Expr.smartAdd derivative_75_14 derivative_128_14).trans (by with_unfolding_all rfl)

theorem derivative_76_14 : e76.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_14 : e77.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_14) (congrArg (Expr.smartMul e16) derivative_76_14)).trans (by with_unfolding_all rfl)

theorem derivative_78_14 : e78.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_14) (congrArg (Expr.smartMul e77) derivative_14_14)).trans (by with_unfolding_all rfl)

theorem derivative_79_14 : e79.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_14 : e80.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_14) (congrArg (Expr.smartMul e79) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_81_14 : e81.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_14 derivative_80_14).trans (by with_unfolding_all rfl)

theorem derivative_85_14 : e85.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_14).trans (by with_unfolding_all rfl)

theorem derivative_82_14 : e82.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_14 : e83.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_14) (congrArg (Expr.smartMul e82) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_84_14 : e84.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_14).trans (by with_unfolding_all rfl)

theorem derivative_86_14 : e86.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_14) (congrArg (Expr.smartMul e85) derivative_84_14)).trans (by with_unfolding_all rfl)

theorem derivative_98_14 : e98.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_14) (congrArg (Expr.smartMul e86) derivative_86_14)).trans (by with_unfolding_all rfl)

theorem derivative_99_14 : e99.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_14).trans (by with_unfolding_all rfl)

theorem derivative_100_14 : e100.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_99_14).trans (by with_unfolding_all rfl)

theorem derivative_101_14 : e101.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_14).trans (by with_unfolding_all rfl)

theorem derivative_112_14 : e112.diff ⟨14, by decide⟩ = e1527 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_14) (congrArg (Expr.smartMul e101) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_113_14 : e113.diff ⟨14, by decide⟩ = e1528 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_14) (congrArg (Expr.smartMul e86) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_114_14 : e114.diff ⟨14, by decide⟩ = e1529 := (congrArg Expr.smartNeg derivative_113_14).trans (by with_unfolding_all rfl)

theorem derivative_115_14 : e115.diff ⟨14, by decide⟩ = e1530 := (congrArg₂ Expr.smartAdd derivative_112_14 derivative_114_14).trans (by with_unfolding_all rfl)

theorem derivative_102_14 : e102.diff ⟨14, by decide⟩ = e1532 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_14) (congrArg (Expr.smartMul e101) derivative_91_14)).trans (by with_unfolding_all rfl)

theorem derivative_103_14 : e103.diff ⟨14, by decide⟩ = e1533 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_14) (congrArg (Expr.smartMul e86) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_104_14 : e104.diff ⟨14, by decide⟩ = e1534 := (congrArg₂ Expr.smartAdd derivative_102_14 derivative_103_14).trans (by with_unfolding_all rfl)

theorem derivative_105_14 : e105.diff ⟨14, by decide⟩ = e1536 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_14) (congrArg (Expr.smartMul e104) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_106_14 : e106.diff ⟨14, by decide⟩ = e1537 := (congrArg Expr.smartNeg derivative_105_14).trans (by with_unfolding_all rfl)

theorem derivative_107_14 : e107.diff ⟨14, by decide⟩ = e1537 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_106_14).trans (by with_unfolding_all rfl)

theorem derivative_108_14 : e108.diff ⟨14, by decide⟩ = e1538 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_14).trans (by with_unfolding_all rfl)

theorem derivative_109_14 : e109.diff ⟨14, by decide⟩ = e1539 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_14) (congrArg (Expr.smartMul e101) derivative_108_14)).trans (by with_unfolding_all rfl)

theorem derivative_110_14 : e110.diff ⟨14, by decide⟩ = e1540 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_14) (congrArg (Expr.smartMul e86) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_111_14 : e111.diff ⟨14, by decide⟩ = e1541 := (congrArg₂ Expr.smartAdd derivative_109_14 derivative_110_14).trans (by with_unfolding_all rfl)

theorem derivative_123_14 : e123.diff ⟨14, by decide⟩ = e1543 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_14) (congrArg (Expr.smartMul e115) derivative_111_14)).trans (by with_unfolding_all rfl)

theorem derivative_124_14 : e124.diff ⟨14, by decide⟩ = e1544 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_14).trans (by with_unfolding_all rfl)

theorem derivative_122_14 : e122.diff ⟨14, by decide⟩ = e1548 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_14) (congrArg (Expr.smartMul e108) derivative_97_14)).trans (by with_unfolding_all rfl)

theorem derivative_125_14 : e125.diff ⟨14, by decide⟩ = e1550 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_14) (congrArg (Expr.smartMul e124) derivative_122_14)).trans (by with_unfolding_all rfl)

theorem derivative_130_14 : e130.diff ⟨14, by decide⟩ = e1552 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_14) (congrArg (Expr.smartMul e129) derivative_125_14)).trans (by with_unfolding_all rfl)

theorem derivative_120_14 : e120.diff ⟨14, by decide⟩ = e1553 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_14).trans (by with_unfolding_all rfl)

theorem derivative_116_14 : e116.diff ⟨14, by decide⟩ = e1555 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_14) (congrArg (Expr.smartMul e101) derivative_104_14)).trans (by with_unfolding_all rfl)

theorem derivative_117_14 : e117.diff ⟨14, by decide⟩ = e1556 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_14) (congrArg (Expr.smartMul e86) derivative_108_14)).trans (by with_unfolding_all rfl)

theorem derivative_118_14 : e118.diff ⟨14, by decide⟩ = e1557 := (congrArg Expr.smartNeg derivative_117_14).trans (by with_unfolding_all rfl)

theorem derivative_119_14 : e119.diff ⟨14, by decide⟩ = e1558 := (congrArg₂ Expr.smartAdd derivative_116_14 derivative_118_14).trans (by with_unfolding_all rfl)

theorem derivative_121_14 : e121.diff ⟨14, by decide⟩ = e1560 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_14) (congrArg (Expr.smartMul e120) derivative_119_14)).trans (by with_unfolding_all rfl)

theorem derivative_131_14 : e131.diff ⟨14, by decide⟩ = e1561 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_14) (congrArg (Expr.smartMul e121) derivative_73_14)).trans (by with_unfolding_all rfl)

theorem derivative_132_14 : e132.diff ⟨14, by decide⟩ = e1562 := (congrArg₂ Expr.smartAdd derivative_130_14 derivative_131_14).trans (by with_unfolding_all rfl)

theorem derivative_149_14 : e149.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_14 : e150.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_14) (congrArg (Expr.smartMul e149) derivative_149_14)).trans (by with_unfolding_all rfl)

theorem derivative_144_14 : e144.diff ⟨14, by decide⟩ = e1564 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_14) (congrArg (Expr.smartMul e121) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_145_14 : e145.diff ⟨14, by decide⟩ = e1564 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_144_14).trans (by with_unfolding_all rfl)

theorem derivative_146_14 : e146.diff ⟨14, by decide⟩ = e1565 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_14).trans (by with_unfolding_all rfl)

theorem derivative_147_14 : e147.diff ⟨14, by decide⟩ = e1566 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_14).trans (by with_unfolding_all rfl)

theorem derivative_148_14 : e148.diff ⟨14, by decide⟩ = e1569 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_14) (congrArg (Expr.smartMul e147) derivative_121_14)).trans (by with_unfolding_all rfl)

theorem derivative_151_14 : e151.diff ⟨14, by decide⟩ = e1571 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_14) (congrArg (Expr.smartMul e148) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_152_14 : e152.diff ⟨14, by decide⟩ = e1572 := (congrArg Expr.smartNeg derivative_151_14).trans (by with_unfolding_all rfl)

theorem derivative_153_14 : e153.diff ⟨14, by decide⟩ = e1572 := (congrArg₂ Expr.smartAdd derivative_150_14 derivative_152_14).trans (by with_unfolding_all rfl)

theorem derivative_154_14 : e154.diff ⟨14, by decide⟩ = e1573 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_14).trans (by with_unfolding_all rfl)

theorem derivative_184_14 : e184.diff ⟨14, by decide⟩ = e1574 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_14).trans (by with_unfolding_all rfl)

theorem derivative_183_14 : e183.diff ⟨14, by decide⟩ = e1576 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_14) (congrArg (Expr.smartMul e148) derivative_67_14)).trans (by with_unfolding_all rfl)

theorem derivative_185_14 : e185.diff ⟨14, by decide⟩ = e1578 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_14) (congrArg (Expr.smartMul e184) derivative_183_14)).trans (by with_unfolding_all rfl)

theorem derivative_186_14 : e186.diff ⟨14, by decide⟩ = e1579 := (congrArg₂ Expr.smartAdd derivative_132_14 derivative_185_14).trans (by with_unfolding_all rfl)

theorem derivative_133_14 : e133.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_14 : e134.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_14) (congrArg (Expr.smartMul e16) derivative_133_14)).trans (by with_unfolding_all rfl)

theorem derivative_135_14 : e135.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_14) (congrArg (Expr.smartMul e134) derivative_14_14)).trans (by with_unfolding_all rfl)

theorem derivative_136_14 : e136.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_14 : e137.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_14) (congrArg (Expr.smartMul e136) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_138_14 : e138.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_14 derivative_137_14).trans (by with_unfolding_all rfl)

theorem derivative_142_14 : e142.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_14).trans (by with_unfolding_all rfl)

theorem derivative_139_14 : e139.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_14 : e140.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_14) (congrArg (Expr.smartMul e139) derivative_2_14)).trans (by with_unfolding_all rfl)

theorem derivative_141_14 : e141.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_14).trans (by with_unfolding_all rfl)

theorem derivative_143_14 : e143.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_14) (congrArg (Expr.smartMul e142) derivative_141_14)).trans (by with_unfolding_all rfl)

theorem derivative_155_14 : e155.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_14) (congrArg (Expr.smartMul e143) derivative_143_14)).trans (by with_unfolding_all rfl)

theorem derivative_156_14 : e156.diff ⟨14, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_14).trans (by with_unfolding_all rfl)

theorem derivative_157_14 : e157.diff ⟨14, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_156_14).trans (by with_unfolding_all rfl)

theorem derivative_158_14 : e158.diff ⟨14, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_14).trans (by with_unfolding_all rfl)

theorem derivative_169_14 : e169.diff ⟨14, by decide⟩ = e1581 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_14) (congrArg (Expr.smartMul e158) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_170_14 : e170.diff ⟨14, by decide⟩ = e1582 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_14) (congrArg (Expr.smartMul e143) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_171_14 : e171.diff ⟨14, by decide⟩ = e1583 := (congrArg Expr.smartNeg derivative_170_14).trans (by with_unfolding_all rfl)

theorem derivative_172_14 : e172.diff ⟨14, by decide⟩ = e1584 := (congrArg₂ Expr.smartAdd derivative_169_14 derivative_171_14).trans (by with_unfolding_all rfl)

theorem derivative_159_14 : e159.diff ⟨14, by decide⟩ = e1586 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_14) (congrArg (Expr.smartMul e158) derivative_148_14)).trans (by with_unfolding_all rfl)

theorem derivative_160_14 : e160.diff ⟨14, by decide⟩ = e1587 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_14) (congrArg (Expr.smartMul e143) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_161_14 : e161.diff ⟨14, by decide⟩ = e1588 := (congrArg₂ Expr.smartAdd derivative_159_14 derivative_160_14).trans (by with_unfolding_all rfl)

theorem derivative_162_14 : e162.diff ⟨14, by decide⟩ = e1590 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_14) (congrArg (Expr.smartMul e161) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_163_14 : e163.diff ⟨14, by decide⟩ = e1591 := (congrArg Expr.smartNeg derivative_162_14).trans (by with_unfolding_all rfl)

theorem derivative_164_14 : e164.diff ⟨14, by decide⟩ = e1591 := (congrArg₂ Expr.smartAdd derivative_27_14 derivative_163_14).trans (by with_unfolding_all rfl)

theorem derivative_165_14 : e165.diff ⟨14, by decide⟩ = e1592 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_14).trans (by with_unfolding_all rfl)

theorem derivative_166_14 : e166.diff ⟨14, by decide⟩ = e1593 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_14) (congrArg (Expr.smartMul e158) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_167_14 : e167.diff ⟨14, by decide⟩ = e1594 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_14) (congrArg (Expr.smartMul e143) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_168_14 : e168.diff ⟨14, by decide⟩ = e1595 := (congrArg₂ Expr.smartAdd derivative_166_14 derivative_167_14).trans (by with_unfolding_all rfl)

theorem derivative_180_14 : e180.diff ⟨14, by decide⟩ = e1597 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_14) (congrArg (Expr.smartMul e172) derivative_168_14)).trans (by with_unfolding_all rfl)

theorem derivative_181_14 : e181.diff ⟨14, by decide⟩ = e1598 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_14).trans (by with_unfolding_all rfl)

theorem derivative_179_14 : e179.diff ⟨14, by decide⟩ = e1602 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_14) (congrArg (Expr.smartMul e165) derivative_154_14)).trans (by with_unfolding_all rfl)

theorem derivative_182_14 : e182.diff ⟨14, by decide⟩ = e1604 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_14) (congrArg (Expr.smartMul e181) derivative_179_14)).trans (by with_unfolding_all rfl)

theorem derivative_187_14 : e187.diff ⟨14, by decide⟩ = e1606 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_14) (congrArg (Expr.smartMul e186) derivative_182_14)).trans (by with_unfolding_all rfl)

theorem derivative_177_14 : e177.diff ⟨14, by decide⟩ = e1607 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_14).trans (by with_unfolding_all rfl)

theorem derivative_173_14 : e173.diff ⟨14, by decide⟩ = e1609 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_14) (congrArg (Expr.smartMul e158) derivative_161_14)).trans (by with_unfolding_all rfl)

theorem derivative_174_14 : e174.diff ⟨14, by decide⟩ = e1610 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_14) (congrArg (Expr.smartMul e143) derivative_165_14)).trans (by with_unfolding_all rfl)

theorem derivative_175_14 : e175.diff ⟨14, by decide⟩ = e1611 := (congrArg Expr.smartNeg derivative_174_14).trans (by with_unfolding_all rfl)

theorem derivative_176_14 : e176.diff ⟨14, by decide⟩ = e1612 := (congrArg₂ Expr.smartAdd derivative_173_14 derivative_175_14).trans (by with_unfolding_all rfl)

theorem derivative_178_14 : e178.diff ⟨14, by decide⟩ = e1614 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_14) (congrArg (Expr.smartMul e177) derivative_176_14)).trans (by with_unfolding_all rfl)

theorem derivative_188_14 : e188.diff ⟨14, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_14 : e189.diff ⟨14, by decide⟩ = e1615 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_14) (congrArg (Expr.smartMul e178) derivative_188_14)).trans (by with_unfolding_all rfl)

theorem derivative_190_14 : e190.diff ⟨14, by decide⟩ = e1616 := (congrArg₂ Expr.smartAdd derivative_187_14 derivative_189_14).trans (by with_unfolding_all rfl)

theorem derivative_9_15 : e9.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_15 : e3.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_15 : e1.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_15 : e0.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_15 : e2.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_15) (congrArg (Expr.smartMul e1) derivative_0_15)).trans (by with_unfolding_all rfl)

theorem derivative_4_15 : e4.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_15) (congrArg (Expr.smartMul e3) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_6_15 : e6.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_15).trans (by with_unfolding_all rfl)

theorem derivative_7_15 : e7.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_15).trans (by with_unfolding_all rfl)

theorem derivative_5_15 : e5.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_15).trans (by with_unfolding_all rfl)

theorem derivative_8_15 : e8.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_15) (congrArg (Expr.smartMul e7) derivative_5_15)).trans (by with_unfolding_all rfl)

theorem derivative_10_15 : e10.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_15 : e11.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_15) (congrArg (Expr.smartMul e8) derivative_10_15)).trans (by with_unfolding_all rfl)

theorem derivative_12_15 : e12.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_15 derivative_11_15).trans (by with_unfolding_all rfl)

theorem derivative_33_15 : e33.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_15 : e34.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_15) (congrArg (Expr.smartMul e33) derivative_33_15)).trans (by with_unfolding_all rfl)

theorem derivative_27_15 : e27.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_15 : e28.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_15) (congrArg (Expr.smartMul e8) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_29_15 : e29.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_28_15).trans (by with_unfolding_all rfl)

theorem derivative_30_15 : e30.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_15).trans (by with_unfolding_all rfl)

theorem derivative_31_15 : e31.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_15).trans (by with_unfolding_all rfl)

theorem derivative_32_15 : e32.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_15) (congrArg (Expr.smartMul e31) derivative_8_15)).trans (by with_unfolding_all rfl)

theorem derivative_35_15 : e35.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_15) (congrArg (Expr.smartMul e32) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_36_15 : e36.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_15).trans (by with_unfolding_all rfl)

theorem derivative_37_15 : e37.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_15 derivative_36_15).trans (by with_unfolding_all rfl)

theorem derivative_38_15 : e38.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_15).trans (by with_unfolding_all rfl)

theorem derivative_69_15 : e69.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_15).trans (by with_unfolding_all rfl)

theorem derivative_67_15 : e67.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_15 : e68.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_15) (congrArg (Expr.smartMul e32) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_70_15 : e70.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_15) (congrArg (Expr.smartMul e69) derivative_68_15)).trans (by with_unfolding_all rfl)

theorem derivative_71_15 : e71.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_15 derivative_70_15).trans (by with_unfolding_all rfl)

theorem derivative_16_15 : e16.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_15 : e15.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_15 : e17.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_15) (congrArg (Expr.smartMul e16) derivative_15_15)).trans (by with_unfolding_all rfl)

theorem derivative_13_15 : e13.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_15 : e14.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_15) (congrArg (Expr.smartMul e0) derivative_13_15)).trans (by with_unfolding_all rfl)

theorem derivative_18_15 : e18.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_15) (congrArg (Expr.smartMul e17) derivative_14_15)).trans (by with_unfolding_all rfl)

theorem derivative_19_15 : e19.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_15 : e20.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_15) (congrArg (Expr.smartMul e19) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_21_15 : e21.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_15 derivative_20_15).trans (by with_unfolding_all rfl)

theorem derivative_25_15 : e25.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_15).trans (by with_unfolding_all rfl)

theorem derivative_22_15 : e22.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_15 : e23.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_15) (congrArg (Expr.smartMul e22) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_24_15 : e24.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_15).trans (by with_unfolding_all rfl)

theorem derivative_26_15 : e26.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_15) (congrArg (Expr.smartMul e25) derivative_24_15)).trans (by with_unfolding_all rfl)

theorem derivative_39_15 : e39.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_15) (congrArg (Expr.smartMul e26) derivative_26_15)).trans (by with_unfolding_all rfl)

theorem derivative_40_15 : e40.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_15).trans (by with_unfolding_all rfl)

theorem derivative_41_15 : e41.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_40_15).trans (by with_unfolding_all rfl)

theorem derivative_42_15 : e42.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_15).trans (by with_unfolding_all rfl)

theorem derivative_53_15 : e53.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_15) (congrArg (Expr.smartMul e42) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_54_15 : e54.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_15) (congrArg (Expr.smartMul e26) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_55_15 : e55.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_15).trans (by with_unfolding_all rfl)

theorem derivative_56_15 : e56.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_15 derivative_55_15).trans (by with_unfolding_all rfl)

theorem derivative_43_15 : e43.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_15) (congrArg (Expr.smartMul e42) derivative_32_15)).trans (by with_unfolding_all rfl)

theorem derivative_44_15 : e44.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_15) (congrArg (Expr.smartMul e26) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_45_15 : e45.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_15 derivative_44_15).trans (by with_unfolding_all rfl)

theorem derivative_46_15 : e46.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_15) (congrArg (Expr.smartMul e45) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_47_15 : e47.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_15).trans (by with_unfolding_all rfl)

theorem derivative_48_15 : e48.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_47_15).trans (by with_unfolding_all rfl)

theorem derivative_49_15 : e49.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_15).trans (by with_unfolding_all rfl)

theorem derivative_50_15 : e50.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_15) (congrArg (Expr.smartMul e42) derivative_49_15)).trans (by with_unfolding_all rfl)

theorem derivative_51_15 : e51.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_15) (congrArg (Expr.smartMul e26) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_52_15 : e52.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_15 derivative_51_15).trans (by with_unfolding_all rfl)

theorem derivative_64_15 : e64.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_15) (congrArg (Expr.smartMul e56) derivative_52_15)).trans (by with_unfolding_all rfl)

theorem derivative_65_15 : e65.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_15).trans (by with_unfolding_all rfl)

theorem derivative_63_15 : e63.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_15) (congrArg (Expr.smartMul e49) derivative_38_15)).trans (by with_unfolding_all rfl)

theorem derivative_66_15 : e66.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_15) (congrArg (Expr.smartMul e65) derivative_63_15)).trans (by with_unfolding_all rfl)

theorem derivative_72_15 : e72.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_15) (congrArg (Expr.smartMul e71) derivative_66_15)).trans (by with_unfolding_all rfl)

theorem derivative_61_15 : e61.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_15).trans (by with_unfolding_all rfl)

theorem derivative_57_15 : e57.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_15) (congrArg (Expr.smartMul e42) derivative_45_15)).trans (by with_unfolding_all rfl)

theorem derivative_58_15 : e58.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_15) (congrArg (Expr.smartMul e26) derivative_49_15)).trans (by with_unfolding_all rfl)

theorem derivative_59_15 : e59.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_15).trans (by with_unfolding_all rfl)

theorem derivative_60_15 : e60.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_15 derivative_59_15).trans (by with_unfolding_all rfl)

theorem derivative_62_15 : e62.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_15) (congrArg (Expr.smartMul e61) derivative_60_15)).trans (by with_unfolding_all rfl)

theorem derivative_73_15 : e73.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_15 : e74.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_15) (congrArg (Expr.smartMul e62) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_75_15 : e75.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_15 derivative_74_15).trans (by with_unfolding_all rfl)

theorem derivative_92_15 : e92.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_15 : e93.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_15) (congrArg (Expr.smartMul e92) derivative_92_15)).trans (by with_unfolding_all rfl)

theorem derivative_87_15 : e87.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_15) (congrArg (Expr.smartMul e62) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_88_15 : e88.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_87_15).trans (by with_unfolding_all rfl)

theorem derivative_89_15 : e89.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_15).trans (by with_unfolding_all rfl)

theorem derivative_90_15 : e90.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_15).trans (by with_unfolding_all rfl)

theorem derivative_91_15 : e91.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_15) (congrArg (Expr.smartMul e90) derivative_62_15)).trans (by with_unfolding_all rfl)

theorem derivative_94_15 : e94.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_15) (congrArg (Expr.smartMul e91) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_95_15 : e95.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_15).trans (by with_unfolding_all rfl)

theorem derivative_96_15 : e96.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_15 derivative_95_15).trans (by with_unfolding_all rfl)

theorem derivative_97_15 : e97.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_15).trans (by with_unfolding_all rfl)

theorem derivative_127_15 : e127.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_15).trans (by with_unfolding_all rfl)

theorem derivative_126_15 : e126.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_15) (congrArg (Expr.smartMul e91) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_128_15 : e128.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_15) (congrArg (Expr.smartMul e127) derivative_126_15)).trans (by with_unfolding_all rfl)

theorem derivative_129_15 : e129.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_15 derivative_128_15).trans (by with_unfolding_all rfl)

theorem derivative_76_15 : e76.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_15 : e77.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_15) (congrArg (Expr.smartMul e16) derivative_76_15)).trans (by with_unfolding_all rfl)

theorem derivative_78_15 : e78.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_15) (congrArg (Expr.smartMul e77) derivative_14_15)).trans (by with_unfolding_all rfl)

theorem derivative_79_15 : e79.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_15 : e80.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_15) (congrArg (Expr.smartMul e79) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_81_15 : e81.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_15 derivative_80_15).trans (by with_unfolding_all rfl)

theorem derivative_85_15 : e85.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_15).trans (by with_unfolding_all rfl)

theorem derivative_82_15 : e82.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_15 : e83.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_15) (congrArg (Expr.smartMul e82) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_84_15 : e84.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_15).trans (by with_unfolding_all rfl)

theorem derivative_86_15 : e86.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_15) (congrArg (Expr.smartMul e85) derivative_84_15)).trans (by with_unfolding_all rfl)

theorem derivative_98_15 : e98.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_15) (congrArg (Expr.smartMul e86) derivative_86_15)).trans (by with_unfolding_all rfl)

theorem derivative_99_15 : e99.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_15).trans (by with_unfolding_all rfl)

theorem derivative_100_15 : e100.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_99_15).trans (by with_unfolding_all rfl)

theorem derivative_101_15 : e101.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_15).trans (by with_unfolding_all rfl)

theorem derivative_112_15 : e112.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_15) (congrArg (Expr.smartMul e101) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_113_15 : e113.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_15) (congrArg (Expr.smartMul e86) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_114_15 : e114.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_15).trans (by with_unfolding_all rfl)

theorem derivative_115_15 : e115.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_15 derivative_114_15).trans (by with_unfolding_all rfl)

theorem derivative_102_15 : e102.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_15) (congrArg (Expr.smartMul e101) derivative_91_15)).trans (by with_unfolding_all rfl)

theorem derivative_103_15 : e103.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_15) (congrArg (Expr.smartMul e86) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_104_15 : e104.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_15 derivative_103_15).trans (by with_unfolding_all rfl)

theorem derivative_105_15 : e105.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_15) (congrArg (Expr.smartMul e104) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_106_15 : e106.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_15).trans (by with_unfolding_all rfl)

theorem derivative_107_15 : e107.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_106_15).trans (by with_unfolding_all rfl)

theorem derivative_108_15 : e108.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_15).trans (by with_unfolding_all rfl)

theorem derivative_109_15 : e109.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_15) (congrArg (Expr.smartMul e101) derivative_108_15)).trans (by with_unfolding_all rfl)

theorem derivative_110_15 : e110.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_15) (congrArg (Expr.smartMul e86) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_111_15 : e111.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_15 derivative_110_15).trans (by with_unfolding_all rfl)

theorem derivative_123_15 : e123.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_15) (congrArg (Expr.smartMul e115) derivative_111_15)).trans (by with_unfolding_all rfl)

theorem derivative_124_15 : e124.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_15).trans (by with_unfolding_all rfl)

theorem derivative_122_15 : e122.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_15) (congrArg (Expr.smartMul e108) derivative_97_15)).trans (by with_unfolding_all rfl)

theorem derivative_125_15 : e125.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_15) (congrArg (Expr.smartMul e124) derivative_122_15)).trans (by with_unfolding_all rfl)

theorem derivative_130_15 : e130.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_15) (congrArg (Expr.smartMul e129) derivative_125_15)).trans (by with_unfolding_all rfl)

theorem derivative_120_15 : e120.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_15).trans (by with_unfolding_all rfl)

theorem derivative_116_15 : e116.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_15) (congrArg (Expr.smartMul e101) derivative_104_15)).trans (by with_unfolding_all rfl)

theorem derivative_117_15 : e117.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_15) (congrArg (Expr.smartMul e86) derivative_108_15)).trans (by with_unfolding_all rfl)

theorem derivative_118_15 : e118.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_15).trans (by with_unfolding_all rfl)

theorem derivative_119_15 : e119.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_15 derivative_118_15).trans (by with_unfolding_all rfl)

theorem derivative_121_15 : e121.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_15) (congrArg (Expr.smartMul e120) derivative_119_15)).trans (by with_unfolding_all rfl)

theorem derivative_131_15 : e131.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_15) (congrArg (Expr.smartMul e121) derivative_73_15)).trans (by with_unfolding_all rfl)

theorem derivative_132_15 : e132.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_130_15 derivative_131_15).trans (by with_unfolding_all rfl)

theorem derivative_149_15 : e149.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_15 : e150.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_15) (congrArg (Expr.smartMul e149) derivative_149_15)).trans (by with_unfolding_all rfl)

theorem derivative_144_15 : e144.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_15) (congrArg (Expr.smartMul e121) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_145_15 : e145.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_144_15).trans (by with_unfolding_all rfl)

theorem derivative_146_15 : e146.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_15).trans (by with_unfolding_all rfl)

theorem derivative_147_15 : e147.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_15).trans (by with_unfolding_all rfl)

theorem derivative_148_15 : e148.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_15) (congrArg (Expr.smartMul e147) derivative_121_15)).trans (by with_unfolding_all rfl)

theorem derivative_151_15 : e151.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_15) (congrArg (Expr.smartMul e148) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_152_15 : e152.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_15).trans (by with_unfolding_all rfl)

theorem derivative_153_15 : e153.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_15 derivative_152_15).trans (by with_unfolding_all rfl)

theorem derivative_154_15 : e154.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_15).trans (by with_unfolding_all rfl)

theorem derivative_184_15 : e184.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_15).trans (by with_unfolding_all rfl)

theorem derivative_183_15 : e183.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_15) (congrArg (Expr.smartMul e148) derivative_67_15)).trans (by with_unfolding_all rfl)

theorem derivative_185_15 : e185.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_15) (congrArg (Expr.smartMul e184) derivative_183_15)).trans (by with_unfolding_all rfl)

theorem derivative_186_15 : e186.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_132_15 derivative_185_15).trans (by with_unfolding_all rfl)

theorem derivative_133_15 : e133.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_15 : e134.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_15) (congrArg (Expr.smartMul e16) derivative_133_15)).trans (by with_unfolding_all rfl)

theorem derivative_135_15 : e135.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_15) (congrArg (Expr.smartMul e134) derivative_14_15)).trans (by with_unfolding_all rfl)

theorem derivative_136_15 : e136.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_15 : e137.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_15) (congrArg (Expr.smartMul e136) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_138_15 : e138.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_15 derivative_137_15).trans (by with_unfolding_all rfl)

theorem derivative_142_15 : e142.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_15).trans (by with_unfolding_all rfl)

theorem derivative_139_15 : e139.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_15 : e140.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_15) (congrArg (Expr.smartMul e139) derivative_2_15)).trans (by with_unfolding_all rfl)

theorem derivative_141_15 : e141.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_15).trans (by with_unfolding_all rfl)

theorem derivative_143_15 : e143.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_15) (congrArg (Expr.smartMul e142) derivative_141_15)).trans (by with_unfolding_all rfl)

theorem derivative_155_15 : e155.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_15) (congrArg (Expr.smartMul e143) derivative_143_15)).trans (by with_unfolding_all rfl)

theorem derivative_156_15 : e156.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_15).trans (by with_unfolding_all rfl)

theorem derivative_157_15 : e157.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_156_15).trans (by with_unfolding_all rfl)

theorem derivative_158_15 : e158.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_15).trans (by with_unfolding_all rfl)

theorem derivative_169_15 : e169.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_15) (congrArg (Expr.smartMul e158) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_170_15 : e170.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_15) (congrArg (Expr.smartMul e143) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_171_15 : e171.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_15).trans (by with_unfolding_all rfl)

theorem derivative_172_15 : e172.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_169_15 derivative_171_15).trans (by with_unfolding_all rfl)

theorem derivative_159_15 : e159.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_15) (congrArg (Expr.smartMul e158) derivative_148_15)).trans (by with_unfolding_all rfl)

theorem derivative_160_15 : e160.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_15) (congrArg (Expr.smartMul e143) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_161_15 : e161.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_159_15 derivative_160_15).trans (by with_unfolding_all rfl)

theorem derivative_162_15 : e162.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_15) (congrArg (Expr.smartMul e161) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_163_15 : e163.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_162_15).trans (by with_unfolding_all rfl)

theorem derivative_164_15 : e164.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_15 derivative_163_15).trans (by with_unfolding_all rfl)

theorem derivative_165_15 : e165.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_15).trans (by with_unfolding_all rfl)

theorem derivative_166_15 : e166.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_15) (congrArg (Expr.smartMul e158) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_167_15 : e167.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_15) (congrArg (Expr.smartMul e143) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_168_15 : e168.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_166_15 derivative_167_15).trans (by with_unfolding_all rfl)

theorem derivative_180_15 : e180.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_15) (congrArg (Expr.smartMul e172) derivative_168_15)).trans (by with_unfolding_all rfl)

theorem derivative_181_15 : e181.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_15).trans (by with_unfolding_all rfl)

theorem derivative_179_15 : e179.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_15) (congrArg (Expr.smartMul e165) derivative_154_15)).trans (by with_unfolding_all rfl)

theorem derivative_182_15 : e182.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_15) (congrArg (Expr.smartMul e181) derivative_179_15)).trans (by with_unfolding_all rfl)

theorem derivative_187_15 : e187.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_15) (congrArg (Expr.smartMul e186) derivative_182_15)).trans (by with_unfolding_all rfl)

theorem derivative_177_15 : e177.diff ⟨15, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_15).trans (by with_unfolding_all rfl)

theorem derivative_173_15 : e173.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_15) (congrArg (Expr.smartMul e158) derivative_161_15)).trans (by with_unfolding_all rfl)

theorem derivative_174_15 : e174.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_15) (congrArg (Expr.smartMul e143) derivative_165_15)).trans (by with_unfolding_all rfl)

theorem derivative_175_15 : e175.diff ⟨15, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_174_15).trans (by with_unfolding_all rfl)

theorem derivative_176_15 : e176.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_173_15 derivative_175_15).trans (by with_unfolding_all rfl)

theorem derivative_178_15 : e178.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_15) (congrArg (Expr.smartMul e177) derivative_176_15)).trans (by with_unfolding_all rfl)

theorem derivative_188_15 : e188.diff ⟨15, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_15 : e189.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_15) (congrArg (Expr.smartMul e178) derivative_188_15)).trans (by with_unfolding_all rfl)

theorem derivative_190_15 : e190.diff ⟨15, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_187_15 derivative_189_15).trans (by with_unfolding_all rfl)

theorem derivative_9_16 : e9.diff ⟨16, by decide⟩ = e27 := by with_unfolding_all rfl

theorem derivative_3_16 : e3.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_16 : e1.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_16 : e0.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_16 : e2.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_16) (congrArg (Expr.smartMul e1) derivative_0_16)).trans (by with_unfolding_all rfl)

theorem derivative_4_16 : e4.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_16) (congrArg (Expr.smartMul e3) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_6_16 : e6.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_16).trans (by with_unfolding_all rfl)

theorem derivative_7_16 : e7.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_16).trans (by with_unfolding_all rfl)

theorem derivative_5_16 : e5.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_16).trans (by with_unfolding_all rfl)

theorem derivative_8_16 : e8.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_16) (congrArg (Expr.smartMul e7) derivative_5_16)).trans (by with_unfolding_all rfl)

theorem derivative_10_16 : e10.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_16 : e11.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_16) (congrArg (Expr.smartMul e8) derivative_10_16)).trans (by with_unfolding_all rfl)

theorem derivative_12_16 : e12.diff ⟨16, by decide⟩ = e27 := (congrArg₂ Expr.smartAdd derivative_9_16 derivative_11_16).trans (by with_unfolding_all rfl)

theorem derivative_33_16 : e33.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_16 : e34.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_16) (congrArg (Expr.smartMul e33) derivative_33_16)).trans (by with_unfolding_all rfl)

theorem derivative_27_16 : e27.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_16 : e28.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_16) (congrArg (Expr.smartMul e8) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_29_16 : e29.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_28_16).trans (by with_unfolding_all rfl)

theorem derivative_30_16 : e30.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_16).trans (by with_unfolding_all rfl)

theorem derivative_31_16 : e31.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_16).trans (by with_unfolding_all rfl)

theorem derivative_32_16 : e32.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_16) (congrArg (Expr.smartMul e31) derivative_8_16)).trans (by with_unfolding_all rfl)

theorem derivative_35_16 : e35.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_16) (congrArg (Expr.smartMul e32) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_36_16 : e36.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_16).trans (by with_unfolding_all rfl)

theorem derivative_37_16 : e37.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_16 derivative_36_16).trans (by with_unfolding_all rfl)

theorem derivative_38_16 : e38.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_16).trans (by with_unfolding_all rfl)

theorem derivative_69_16 : e69.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_16).trans (by with_unfolding_all rfl)

theorem derivative_67_16 : e67.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_16 : e68.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_16) (congrArg (Expr.smartMul e32) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_70_16 : e70.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_16) (congrArg (Expr.smartMul e69) derivative_68_16)).trans (by with_unfolding_all rfl)

theorem derivative_71_16 : e71.diff ⟨16, by decide⟩ = e27 := (congrArg₂ Expr.smartAdd derivative_12_16 derivative_70_16).trans (by with_unfolding_all rfl)

theorem derivative_16_16 : e16.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_16 : e15.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_16 : e17.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_16) (congrArg (Expr.smartMul e16) derivative_15_16)).trans (by with_unfolding_all rfl)

theorem derivative_13_16 : e13.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_16 : e14.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_16) (congrArg (Expr.smartMul e0) derivative_13_16)).trans (by with_unfolding_all rfl)

theorem derivative_18_16 : e18.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_16) (congrArg (Expr.smartMul e17) derivative_14_16)).trans (by with_unfolding_all rfl)

theorem derivative_19_16 : e19.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_16 : e20.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_16) (congrArg (Expr.smartMul e19) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_21_16 : e21.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_16 derivative_20_16).trans (by with_unfolding_all rfl)

theorem derivative_25_16 : e25.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_16).trans (by with_unfolding_all rfl)

theorem derivative_22_16 : e22.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_16 : e23.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_16) (congrArg (Expr.smartMul e22) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_24_16 : e24.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_16).trans (by with_unfolding_all rfl)

theorem derivative_26_16 : e26.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_16) (congrArg (Expr.smartMul e25) derivative_24_16)).trans (by with_unfolding_all rfl)

theorem derivative_39_16 : e39.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_16) (congrArg (Expr.smartMul e26) derivative_26_16)).trans (by with_unfolding_all rfl)

theorem derivative_40_16 : e40.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_16).trans (by with_unfolding_all rfl)

theorem derivative_41_16 : e41.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_40_16).trans (by with_unfolding_all rfl)

theorem derivative_42_16 : e42.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_16).trans (by with_unfolding_all rfl)

theorem derivative_53_16 : e53.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_16) (congrArg (Expr.smartMul e42) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_54_16 : e54.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_16) (congrArg (Expr.smartMul e26) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_55_16 : e55.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_16).trans (by with_unfolding_all rfl)

theorem derivative_56_16 : e56.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_16 derivative_55_16).trans (by with_unfolding_all rfl)

theorem derivative_43_16 : e43.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_16) (congrArg (Expr.smartMul e42) derivative_32_16)).trans (by with_unfolding_all rfl)

theorem derivative_44_16 : e44.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_16) (congrArg (Expr.smartMul e26) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_45_16 : e45.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_16 derivative_44_16).trans (by with_unfolding_all rfl)

theorem derivative_46_16 : e46.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_16) (congrArg (Expr.smartMul e45) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_47_16 : e47.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_16).trans (by with_unfolding_all rfl)

theorem derivative_48_16 : e48.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_47_16).trans (by with_unfolding_all rfl)

theorem derivative_49_16 : e49.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_16).trans (by with_unfolding_all rfl)

theorem derivative_50_16 : e50.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_16) (congrArg (Expr.smartMul e42) derivative_49_16)).trans (by with_unfolding_all rfl)

theorem derivative_51_16 : e51.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_16) (congrArg (Expr.smartMul e26) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_52_16 : e52.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_16 derivative_51_16).trans (by with_unfolding_all rfl)

theorem derivative_64_16 : e64.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_16) (congrArg (Expr.smartMul e56) derivative_52_16)).trans (by with_unfolding_all rfl)

theorem derivative_65_16 : e65.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_16).trans (by with_unfolding_all rfl)

theorem derivative_63_16 : e63.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_16) (congrArg (Expr.smartMul e49) derivative_38_16)).trans (by with_unfolding_all rfl)

theorem derivative_66_16 : e66.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_16) (congrArg (Expr.smartMul e65) derivative_63_16)).trans (by with_unfolding_all rfl)

theorem derivative_72_16 : e72.diff ⟨16, by decide⟩ = e66 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_16) (congrArg (Expr.smartMul e71) derivative_66_16)).trans (by with_unfolding_all rfl)

theorem derivative_61_16 : e61.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_16).trans (by with_unfolding_all rfl)

theorem derivative_57_16 : e57.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_16) (congrArg (Expr.smartMul e42) derivative_45_16)).trans (by with_unfolding_all rfl)

theorem derivative_58_16 : e58.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_16) (congrArg (Expr.smartMul e26) derivative_49_16)).trans (by with_unfolding_all rfl)

theorem derivative_59_16 : e59.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_16).trans (by with_unfolding_all rfl)

theorem derivative_60_16 : e60.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_16 derivative_59_16).trans (by with_unfolding_all rfl)

theorem derivative_62_16 : e62.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_16) (congrArg (Expr.smartMul e61) derivative_60_16)).trans (by with_unfolding_all rfl)

theorem derivative_73_16 : e73.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_16 : e74.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_16) (congrArg (Expr.smartMul e62) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_75_16 : e75.diff ⟨16, by decide⟩ = e66 := (congrArg₂ Expr.smartAdd derivative_72_16 derivative_74_16).trans (by with_unfolding_all rfl)

theorem derivative_92_16 : e92.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_16 : e93.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_16) (congrArg (Expr.smartMul e92) derivative_92_16)).trans (by with_unfolding_all rfl)

theorem derivative_87_16 : e87.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_16) (congrArg (Expr.smartMul e62) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_88_16 : e88.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_87_16).trans (by with_unfolding_all rfl)

theorem derivative_89_16 : e89.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_16).trans (by with_unfolding_all rfl)

theorem derivative_90_16 : e90.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_16).trans (by with_unfolding_all rfl)

theorem derivative_91_16 : e91.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_16) (congrArg (Expr.smartMul e90) derivative_62_16)).trans (by with_unfolding_all rfl)

theorem derivative_94_16 : e94.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_16) (congrArg (Expr.smartMul e91) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_95_16 : e95.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_16).trans (by with_unfolding_all rfl)

theorem derivative_96_16 : e96.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_16 derivative_95_16).trans (by with_unfolding_all rfl)

theorem derivative_97_16 : e97.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_16).trans (by with_unfolding_all rfl)

theorem derivative_127_16 : e127.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_16).trans (by with_unfolding_all rfl)

theorem derivative_126_16 : e126.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_16) (congrArg (Expr.smartMul e91) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_128_16 : e128.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_16) (congrArg (Expr.smartMul e127) derivative_126_16)).trans (by with_unfolding_all rfl)

theorem derivative_129_16 : e129.diff ⟨16, by decide⟩ = e66 := (congrArg₂ Expr.smartAdd derivative_75_16 derivative_128_16).trans (by with_unfolding_all rfl)

theorem derivative_76_16 : e76.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_16 : e77.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_16) (congrArg (Expr.smartMul e16) derivative_76_16)).trans (by with_unfolding_all rfl)

theorem derivative_78_16 : e78.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_16) (congrArg (Expr.smartMul e77) derivative_14_16)).trans (by with_unfolding_all rfl)

theorem derivative_79_16 : e79.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_16 : e80.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_16) (congrArg (Expr.smartMul e79) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_81_16 : e81.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_16 derivative_80_16).trans (by with_unfolding_all rfl)

theorem derivative_85_16 : e85.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_16).trans (by with_unfolding_all rfl)

theorem derivative_82_16 : e82.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_16 : e83.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_16) (congrArg (Expr.smartMul e82) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_84_16 : e84.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_16).trans (by with_unfolding_all rfl)

theorem derivative_86_16 : e86.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_16) (congrArg (Expr.smartMul e85) derivative_84_16)).trans (by with_unfolding_all rfl)

theorem derivative_98_16 : e98.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_16) (congrArg (Expr.smartMul e86) derivative_86_16)).trans (by with_unfolding_all rfl)

theorem derivative_99_16 : e99.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_16).trans (by with_unfolding_all rfl)

theorem derivative_100_16 : e100.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_99_16).trans (by with_unfolding_all rfl)

theorem derivative_101_16 : e101.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_16).trans (by with_unfolding_all rfl)

theorem derivative_112_16 : e112.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_16) (congrArg (Expr.smartMul e101) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_113_16 : e113.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_16) (congrArg (Expr.smartMul e86) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_114_16 : e114.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_16).trans (by with_unfolding_all rfl)

theorem derivative_115_16 : e115.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_16 derivative_114_16).trans (by with_unfolding_all rfl)

theorem derivative_102_16 : e102.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_16) (congrArg (Expr.smartMul e101) derivative_91_16)).trans (by with_unfolding_all rfl)

theorem derivative_103_16 : e103.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_16) (congrArg (Expr.smartMul e86) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_104_16 : e104.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_16 derivative_103_16).trans (by with_unfolding_all rfl)

theorem derivative_105_16 : e105.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_16) (congrArg (Expr.smartMul e104) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_106_16 : e106.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_16).trans (by with_unfolding_all rfl)

theorem derivative_107_16 : e107.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_106_16).trans (by with_unfolding_all rfl)

theorem derivative_108_16 : e108.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_16).trans (by with_unfolding_all rfl)

theorem derivative_109_16 : e109.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_16) (congrArg (Expr.smartMul e101) derivative_108_16)).trans (by with_unfolding_all rfl)

theorem derivative_110_16 : e110.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_16) (congrArg (Expr.smartMul e86) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_111_16 : e111.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_16 derivative_110_16).trans (by with_unfolding_all rfl)

theorem derivative_123_16 : e123.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_16) (congrArg (Expr.smartMul e115) derivative_111_16)).trans (by with_unfolding_all rfl)

theorem derivative_124_16 : e124.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_16).trans (by with_unfolding_all rfl)

theorem derivative_122_16 : e122.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_16) (congrArg (Expr.smartMul e108) derivative_97_16)).trans (by with_unfolding_all rfl)

theorem derivative_125_16 : e125.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_16) (congrArg (Expr.smartMul e124) derivative_122_16)).trans (by with_unfolding_all rfl)

theorem derivative_130_16 : e130.diff ⟨16, by decide⟩ = e1617 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_16) (congrArg (Expr.smartMul e129) derivative_125_16)).trans (by with_unfolding_all rfl)

theorem derivative_120_16 : e120.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_16).trans (by with_unfolding_all rfl)

theorem derivative_116_16 : e116.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_16) (congrArg (Expr.smartMul e101) derivative_104_16)).trans (by with_unfolding_all rfl)

theorem derivative_117_16 : e117.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_16) (congrArg (Expr.smartMul e86) derivative_108_16)).trans (by with_unfolding_all rfl)

theorem derivative_118_16 : e118.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_16).trans (by with_unfolding_all rfl)

theorem derivative_119_16 : e119.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_16 derivative_118_16).trans (by with_unfolding_all rfl)

theorem derivative_121_16 : e121.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_16) (congrArg (Expr.smartMul e120) derivative_119_16)).trans (by with_unfolding_all rfl)

theorem derivative_131_16 : e131.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_16) (congrArg (Expr.smartMul e121) derivative_73_16)).trans (by with_unfolding_all rfl)

theorem derivative_132_16 : e132.diff ⟨16, by decide⟩ = e1617 := (congrArg₂ Expr.smartAdd derivative_130_16 derivative_131_16).trans (by with_unfolding_all rfl)

theorem derivative_149_16 : e149.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_16 : e150.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_16) (congrArg (Expr.smartMul e149) derivative_149_16)).trans (by with_unfolding_all rfl)

theorem derivative_144_16 : e144.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_16) (congrArg (Expr.smartMul e121) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_145_16 : e145.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_144_16).trans (by with_unfolding_all rfl)

theorem derivative_146_16 : e146.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_16).trans (by with_unfolding_all rfl)

theorem derivative_147_16 : e147.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_16).trans (by with_unfolding_all rfl)

theorem derivative_148_16 : e148.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_16) (congrArg (Expr.smartMul e147) derivative_121_16)).trans (by with_unfolding_all rfl)

theorem derivative_151_16 : e151.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_16) (congrArg (Expr.smartMul e148) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_152_16 : e152.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_16).trans (by with_unfolding_all rfl)

theorem derivative_153_16 : e153.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_16 derivative_152_16).trans (by with_unfolding_all rfl)

theorem derivative_154_16 : e154.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_16).trans (by with_unfolding_all rfl)

theorem derivative_184_16 : e184.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_16).trans (by with_unfolding_all rfl)

theorem derivative_183_16 : e183.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_16) (congrArg (Expr.smartMul e148) derivative_67_16)).trans (by with_unfolding_all rfl)

theorem derivative_185_16 : e185.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_16) (congrArg (Expr.smartMul e184) derivative_183_16)).trans (by with_unfolding_all rfl)

theorem derivative_186_16 : e186.diff ⟨16, by decide⟩ = e1617 := (congrArg₂ Expr.smartAdd derivative_132_16 derivative_185_16).trans (by with_unfolding_all rfl)

theorem derivative_133_16 : e133.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_16 : e134.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_16) (congrArg (Expr.smartMul e16) derivative_133_16)).trans (by with_unfolding_all rfl)

theorem derivative_135_16 : e135.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_16) (congrArg (Expr.smartMul e134) derivative_14_16)).trans (by with_unfolding_all rfl)

theorem derivative_136_16 : e136.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_16 : e137.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_16) (congrArg (Expr.smartMul e136) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_138_16 : e138.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_16 derivative_137_16).trans (by with_unfolding_all rfl)

theorem derivative_142_16 : e142.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_16).trans (by with_unfolding_all rfl)

theorem derivative_139_16 : e139.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_16 : e140.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_16) (congrArg (Expr.smartMul e139) derivative_2_16)).trans (by with_unfolding_all rfl)

theorem derivative_141_16 : e141.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_16).trans (by with_unfolding_all rfl)

theorem derivative_143_16 : e143.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_16) (congrArg (Expr.smartMul e142) derivative_141_16)).trans (by with_unfolding_all rfl)

theorem derivative_155_16 : e155.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_16) (congrArg (Expr.smartMul e143) derivative_143_16)).trans (by with_unfolding_all rfl)

theorem derivative_156_16 : e156.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_16).trans (by with_unfolding_all rfl)

theorem derivative_157_16 : e157.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_156_16).trans (by with_unfolding_all rfl)

theorem derivative_158_16 : e158.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_16).trans (by with_unfolding_all rfl)

theorem derivative_169_16 : e169.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_16) (congrArg (Expr.smartMul e158) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_170_16 : e170.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_16) (congrArg (Expr.smartMul e143) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_171_16 : e171.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_16).trans (by with_unfolding_all rfl)

theorem derivative_172_16 : e172.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_169_16 derivative_171_16).trans (by with_unfolding_all rfl)

theorem derivative_159_16 : e159.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_16) (congrArg (Expr.smartMul e158) derivative_148_16)).trans (by with_unfolding_all rfl)

theorem derivative_160_16 : e160.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_16) (congrArg (Expr.smartMul e143) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_161_16 : e161.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_159_16 derivative_160_16).trans (by with_unfolding_all rfl)

theorem derivative_162_16 : e162.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_16) (congrArg (Expr.smartMul e161) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_163_16 : e163.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_162_16).trans (by with_unfolding_all rfl)

theorem derivative_164_16 : e164.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_16 derivative_163_16).trans (by with_unfolding_all rfl)

theorem derivative_165_16 : e165.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_16).trans (by with_unfolding_all rfl)

theorem derivative_166_16 : e166.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_16) (congrArg (Expr.smartMul e158) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_167_16 : e167.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_16) (congrArg (Expr.smartMul e143) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_168_16 : e168.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_166_16 derivative_167_16).trans (by with_unfolding_all rfl)

theorem derivative_180_16 : e180.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_16) (congrArg (Expr.smartMul e172) derivative_168_16)).trans (by with_unfolding_all rfl)

theorem derivative_181_16 : e181.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_16).trans (by with_unfolding_all rfl)

theorem derivative_179_16 : e179.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_16) (congrArg (Expr.smartMul e165) derivative_154_16)).trans (by with_unfolding_all rfl)

theorem derivative_182_16 : e182.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_16) (congrArg (Expr.smartMul e181) derivative_179_16)).trans (by with_unfolding_all rfl)

theorem derivative_187_16 : e187.diff ⟨16, by decide⟩ = e1618 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_16) (congrArg (Expr.smartMul e186) derivative_182_16)).trans (by with_unfolding_all rfl)

theorem derivative_177_16 : e177.diff ⟨16, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_16).trans (by with_unfolding_all rfl)

theorem derivative_173_16 : e173.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_16) (congrArg (Expr.smartMul e158) derivative_161_16)).trans (by with_unfolding_all rfl)

theorem derivative_174_16 : e174.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_16) (congrArg (Expr.smartMul e143) derivative_165_16)).trans (by with_unfolding_all rfl)

theorem derivative_175_16 : e175.diff ⟨16, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_174_16).trans (by with_unfolding_all rfl)

theorem derivative_176_16 : e176.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_173_16 derivative_175_16).trans (by with_unfolding_all rfl)

theorem derivative_178_16 : e178.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_16) (congrArg (Expr.smartMul e177) derivative_176_16)).trans (by with_unfolding_all rfl)

theorem derivative_188_16 : e188.diff ⟨16, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_16 : e189.diff ⟨16, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_16) (congrArg (Expr.smartMul e178) derivative_188_16)).trans (by with_unfolding_all rfl)

theorem derivative_190_16 : e190.diff ⟨16, by decide⟩ = e1618 := (congrArg₂ Expr.smartAdd derivative_187_16 derivative_189_16).trans (by with_unfolding_all rfl)

theorem derivative_9_17 : e9.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_3_17 : e3.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_1_17 : e1.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_0_17 : e0.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_2_17 : e2.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e0) derivative_1_17) (congrArg (Expr.smartMul e1) derivative_0_17)).trans (by with_unfolding_all rfl)

theorem derivative_4_17 : e4.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_3_17) (congrArg (Expr.smartMul e3) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_6_17 : e6.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e4))) derivative_4_17).trans (by with_unfolding_all rfl)

theorem derivative_7_17 : e7.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e6 e6)))) derivative_6_17).trans (by with_unfolding_all rfl)

theorem derivative_5_17 : e5.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e4)) derivative_4_17).trans (by with_unfolding_all rfl)

theorem derivative_8_17 : e8.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e5) derivative_7_17) (congrArg (Expr.smartMul e7) derivative_5_17)).trans (by with_unfolding_all rfl)

theorem derivative_10_17 : e10.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_11_17 : e11.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e10) derivative_8_17) (congrArg (Expr.smartMul e8) derivative_10_17)).trans (by with_unfolding_all rfl)

theorem derivative_12_17 : e12.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_9_17 derivative_11_17).trans (by with_unfolding_all rfl)

theorem derivative_33_17 : e33.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_34_17 : e34.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e33) derivative_33_17) (congrArg (Expr.smartMul e33) derivative_33_17)).trans (by with_unfolding_all rfl)

theorem derivative_27_17 : e27.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_28_17 : e28.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_8_17) (congrArg (Expr.smartMul e8) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_29_17 : e29.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_28_17).trans (by with_unfolding_all rfl)

theorem derivative_30_17 : e30.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e29)))) derivative_29_17).trans (by with_unfolding_all rfl)

theorem derivative_31_17 : e31.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e30 e30)))) derivative_30_17).trans (by with_unfolding_all rfl)

theorem derivative_32_17 : e32.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e8) derivative_31_17) (congrArg (Expr.smartMul e31) derivative_8_17)).trans (by with_unfolding_all rfl)

theorem derivative_35_17 : e35.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_32_17) (congrArg (Expr.smartMul e32) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_36_17 : e36.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_35_17).trans (by with_unfolding_all rfl)

theorem derivative_37_17 : e37.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_34_17 derivative_36_17).trans (by with_unfolding_all rfl)

theorem derivative_38_17 : e38.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e37)))) derivative_37_17).trans (by with_unfolding_all rfl)

theorem derivative_69_17 : e69.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e38 e38)))) derivative_38_17).trans (by with_unfolding_all rfl)

theorem derivative_67_17 : e67.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_68_17 : e68.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_32_17) (congrArg (Expr.smartMul e32) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_70_17 : e70.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e68) derivative_69_17) (congrArg (Expr.smartMul e69) derivative_68_17)).trans (by with_unfolding_all rfl)

theorem derivative_71_17 : e71.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_12_17 derivative_70_17).trans (by with_unfolding_all rfl)

theorem derivative_16_17 : e16.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_15_17 : e15.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_17_17 : e17.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e15) derivative_16_17) (congrArg (Expr.smartMul e16) derivative_15_17)).trans (by with_unfolding_all rfl)

theorem derivative_13_17 : e13.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_14_17 : e14.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e13) derivative_0_17) (congrArg (Expr.smartMul e0) derivative_13_17)).trans (by with_unfolding_all rfl)

theorem derivative_18_17 : e18.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_17_17) (congrArg (Expr.smartMul e17) derivative_14_17)).trans (by with_unfolding_all rfl)

theorem derivative_19_17 : e19.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_20_17 : e20.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_19_17) (congrArg (Expr.smartMul e19) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_21_17 : e21.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_18_17 derivative_20_17).trans (by with_unfolding_all rfl)

theorem derivative_25_17 : e25.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e21))) derivative_21_17).trans (by with_unfolding_all rfl)

theorem derivative_22_17 : e22.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_23_17 : e23.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_22_17) (congrArg (Expr.smartMul e22) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_24_17 : e24.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e23)) derivative_23_17).trans (by with_unfolding_all rfl)

theorem derivative_26_17 : e26.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e24) derivative_25_17) (congrArg (Expr.smartMul e25) derivative_24_17)).trans (by with_unfolding_all rfl)

theorem derivative_39_17 : e39.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e26) derivative_26_17) (congrArg (Expr.smartMul e26) derivative_26_17)).trans (by with_unfolding_all rfl)

theorem derivative_40_17 : e40.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_39_17).trans (by with_unfolding_all rfl)

theorem derivative_41_17 : e41.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_40_17).trans (by with_unfolding_all rfl)

theorem derivative_42_17 : e42.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e41)))) derivative_41_17).trans (by with_unfolding_all rfl)

theorem derivative_53_17 : e53.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_42_17) (congrArg (Expr.smartMul e42) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_54_17 : e54.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_26_17) (congrArg (Expr.smartMul e26) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_55_17 : e55.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_54_17).trans (by with_unfolding_all rfl)

theorem derivative_56_17 : e56.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_53_17 derivative_55_17).trans (by with_unfolding_all rfl)

theorem derivative_43_17 : e43.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e32) derivative_42_17) (congrArg (Expr.smartMul e42) derivative_32_17)).trans (by with_unfolding_all rfl)

theorem derivative_44_17 : e44.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_26_17) (congrArg (Expr.smartMul e26) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_45_17 : e45.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_43_17 derivative_44_17).trans (by with_unfolding_all rfl)

theorem derivative_46_17 : e46.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_45_17) (congrArg (Expr.smartMul e45) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_47_17 : e47.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_46_17).trans (by with_unfolding_all rfl)

theorem derivative_48_17 : e48.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_47_17).trans (by with_unfolding_all rfl)

theorem derivative_49_17 : e49.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e48)))) derivative_48_17).trans (by with_unfolding_all rfl)

theorem derivative_50_17 : e50.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_42_17) (congrArg (Expr.smartMul e42) derivative_49_17)).trans (by with_unfolding_all rfl)

theorem derivative_51_17 : e51.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_26_17) (congrArg (Expr.smartMul e26) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_52_17 : e52.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_50_17 derivative_51_17).trans (by with_unfolding_all rfl)

theorem derivative_64_17 : e64.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e52) derivative_56_17) (congrArg (Expr.smartMul e56) derivative_52_17)).trans (by with_unfolding_all rfl)

theorem derivative_65_17 : e65.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e64 e64)))) derivative_64_17).trans (by with_unfolding_all rfl)

theorem derivative_63_17 : e63.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e38) derivative_49_17) (congrArg (Expr.smartMul e49) derivative_38_17)).trans (by with_unfolding_all rfl)

theorem derivative_66_17 : e66.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e63) derivative_65_17) (congrArg (Expr.smartMul e65) derivative_63_17)).trans (by with_unfolding_all rfl)

theorem derivative_72_17 : e72.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e66) derivative_71_17) (congrArg (Expr.smartMul e71) derivative_66_17)).trans (by with_unfolding_all rfl)

theorem derivative_61_17 : e61.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e52 e52)))) derivative_52_17).trans (by with_unfolding_all rfl)

theorem derivative_57_17 : e57.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e45) derivative_42_17) (congrArg (Expr.smartMul e42) derivative_45_17)).trans (by with_unfolding_all rfl)

theorem derivative_58_17 : e58.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e49) derivative_26_17) (congrArg (Expr.smartMul e26) derivative_49_17)).trans (by with_unfolding_all rfl)

theorem derivative_59_17 : e59.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_58_17).trans (by with_unfolding_all rfl)

theorem derivative_60_17 : e60.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_57_17 derivative_59_17).trans (by with_unfolding_all rfl)

theorem derivative_62_17 : e62.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e60) derivative_61_17) (congrArg (Expr.smartMul e61) derivative_60_17)).trans (by with_unfolding_all rfl)

theorem derivative_73_17 : e73.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_74_17 : e74.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_62_17) (congrArg (Expr.smartMul e62) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_75_17 : e75.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_72_17 derivative_74_17).trans (by with_unfolding_all rfl)

theorem derivative_92_17 : e92.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_93_17 : e93.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e92) derivative_92_17) (congrArg (Expr.smartMul e92) derivative_92_17)).trans (by with_unfolding_all rfl)

theorem derivative_87_17 : e87.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_62_17) (congrArg (Expr.smartMul e62) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_88_17 : e88.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_87_17).trans (by with_unfolding_all rfl)

theorem derivative_89_17 : e89.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e88)))) derivative_88_17).trans (by with_unfolding_all rfl)

theorem derivative_90_17 : e90.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e89 e89)))) derivative_89_17).trans (by with_unfolding_all rfl)

theorem derivative_91_17 : e91.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e62) derivative_90_17) (congrArg (Expr.smartMul e90) derivative_62_17)).trans (by with_unfolding_all rfl)

theorem derivative_94_17 : e94.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_91_17) (congrArg (Expr.smartMul e91) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_95_17 : e95.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_94_17).trans (by with_unfolding_all rfl)

theorem derivative_96_17 : e96.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_93_17 derivative_95_17).trans (by with_unfolding_all rfl)

theorem derivative_97_17 : e97.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e96)))) derivative_96_17).trans (by with_unfolding_all rfl)

theorem derivative_127_17 : e127.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e97 e97)))) derivative_97_17).trans (by with_unfolding_all rfl)

theorem derivative_126_17 : e126.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_91_17) (congrArg (Expr.smartMul e91) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_128_17 : e128.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e126) derivative_127_17) (congrArg (Expr.smartMul e127) derivative_126_17)).trans (by with_unfolding_all rfl)

theorem derivative_129_17 : e129.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_75_17 derivative_128_17).trans (by with_unfolding_all rfl)

theorem derivative_76_17 : e76.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_77_17 : e77.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e76) derivative_16_17) (congrArg (Expr.smartMul e16) derivative_76_17)).trans (by with_unfolding_all rfl)

theorem derivative_78_17 : e78.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_77_17) (congrArg (Expr.smartMul e77) derivative_14_17)).trans (by with_unfolding_all rfl)

theorem derivative_79_17 : e79.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_80_17 : e80.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_79_17) (congrArg (Expr.smartMul e79) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_81_17 : e81.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_78_17 derivative_80_17).trans (by with_unfolding_all rfl)

theorem derivative_85_17 : e85.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e81))) derivative_81_17).trans (by with_unfolding_all rfl)

theorem derivative_82_17 : e82.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_83_17 : e83.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_82_17) (congrArg (Expr.smartMul e82) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_84_17 : e84.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e83)) derivative_83_17).trans (by with_unfolding_all rfl)

theorem derivative_86_17 : e86.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e84) derivative_85_17) (congrArg (Expr.smartMul e85) derivative_84_17)).trans (by with_unfolding_all rfl)

theorem derivative_98_17 : e98.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e86) derivative_86_17) (congrArg (Expr.smartMul e86) derivative_86_17)).trans (by with_unfolding_all rfl)

theorem derivative_99_17 : e99.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_98_17).trans (by with_unfolding_all rfl)

theorem derivative_100_17 : e100.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_99_17).trans (by with_unfolding_all rfl)

theorem derivative_101_17 : e101.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e100)))) derivative_100_17).trans (by with_unfolding_all rfl)

theorem derivative_112_17 : e112.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_101_17) (congrArg (Expr.smartMul e101) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_113_17 : e113.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_86_17) (congrArg (Expr.smartMul e86) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_114_17 : e114.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_113_17).trans (by with_unfolding_all rfl)

theorem derivative_115_17 : e115.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_112_17 derivative_114_17).trans (by with_unfolding_all rfl)

theorem derivative_102_17 : e102.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e91) derivative_101_17) (congrArg (Expr.smartMul e101) derivative_91_17)).trans (by with_unfolding_all rfl)

theorem derivative_103_17 : e103.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_86_17) (congrArg (Expr.smartMul e86) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_104_17 : e104.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_102_17 derivative_103_17).trans (by with_unfolding_all rfl)

theorem derivative_105_17 : e105.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_104_17) (congrArg (Expr.smartMul e104) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_106_17 : e106.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_105_17).trans (by with_unfolding_all rfl)

theorem derivative_107_17 : e107.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_106_17).trans (by with_unfolding_all rfl)

theorem derivative_108_17 : e108.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e107)))) derivative_107_17).trans (by with_unfolding_all rfl)

theorem derivative_109_17 : e109.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_101_17) (congrArg (Expr.smartMul e101) derivative_108_17)).trans (by with_unfolding_all rfl)

theorem derivative_110_17 : e110.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_86_17) (congrArg (Expr.smartMul e86) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_111_17 : e111.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_109_17 derivative_110_17).trans (by with_unfolding_all rfl)

theorem derivative_123_17 : e123.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e111) derivative_115_17) (congrArg (Expr.smartMul e115) derivative_111_17)).trans (by with_unfolding_all rfl)

theorem derivative_124_17 : e124.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e123 e123)))) derivative_123_17).trans (by with_unfolding_all rfl)

theorem derivative_122_17 : e122.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e97) derivative_108_17) (congrArg (Expr.smartMul e108) derivative_97_17)).trans (by with_unfolding_all rfl)

theorem derivative_125_17 : e125.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e122) derivative_124_17) (congrArg (Expr.smartMul e124) derivative_122_17)).trans (by with_unfolding_all rfl)

theorem derivative_130_17 : e130.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e125) derivative_129_17) (congrArg (Expr.smartMul e129) derivative_125_17)).trans (by with_unfolding_all rfl)

theorem derivative_120_17 : e120.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e111 e111)))) derivative_111_17).trans (by with_unfolding_all rfl)

theorem derivative_116_17 : e116.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e104) derivative_101_17) (congrArg (Expr.smartMul e101) derivative_104_17)).trans (by with_unfolding_all rfl)

theorem derivative_117_17 : e117.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e108) derivative_86_17) (congrArg (Expr.smartMul e86) derivative_108_17)).trans (by with_unfolding_all rfl)

theorem derivative_118_17 : e118.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_117_17).trans (by with_unfolding_all rfl)

theorem derivative_119_17 : e119.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_116_17 derivative_118_17).trans (by with_unfolding_all rfl)

theorem derivative_121_17 : e121.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e119) derivative_120_17) (congrArg (Expr.smartMul e120) derivative_119_17)).trans (by with_unfolding_all rfl)

theorem derivative_131_17 : e131.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e73) derivative_121_17) (congrArg (Expr.smartMul e121) derivative_73_17)).trans (by with_unfolding_all rfl)

theorem derivative_132_17 : e132.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_130_17 derivative_131_17).trans (by with_unfolding_all rfl)

theorem derivative_149_17 : e149.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_150_17 : e150.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e149) derivative_149_17) (congrArg (Expr.smartMul e149) derivative_149_17)).trans (by with_unfolding_all rfl)

theorem derivative_144_17 : e144.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_121_17) (congrArg (Expr.smartMul e121) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_145_17 : e145.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_144_17).trans (by with_unfolding_all rfl)

theorem derivative_146_17 : e146.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e145)))) derivative_145_17).trans (by with_unfolding_all rfl)

theorem derivative_147_17 : e147.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e146 e146)))) derivative_146_17).trans (by with_unfolding_all rfl)

theorem derivative_148_17 : e148.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e121) derivative_147_17) (congrArg (Expr.smartMul e147) derivative_121_17)).trans (by with_unfolding_all rfl)

theorem derivative_151_17 : e151.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_148_17) (congrArg (Expr.smartMul e148) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_152_17 : e152.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_151_17).trans (by with_unfolding_all rfl)

theorem derivative_153_17 : e153.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_150_17 derivative_152_17).trans (by with_unfolding_all rfl)

theorem derivative_154_17 : e154.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e153)))) derivative_153_17).trans (by with_unfolding_all rfl)

theorem derivative_184_17 : e184.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e154 e154)))) derivative_154_17).trans (by with_unfolding_all rfl)

theorem derivative_183_17 : e183.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e67) derivative_148_17) (congrArg (Expr.smartMul e148) derivative_67_17)).trans (by with_unfolding_all rfl)

theorem derivative_185_17 : e185.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e183) derivative_184_17) (congrArg (Expr.smartMul e184) derivative_183_17)).trans (by with_unfolding_all rfl)

theorem derivative_186_17 : e186.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_132_17 derivative_185_17).trans (by with_unfolding_all rfl)

theorem derivative_133_17 : e133.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_134_17 : e134.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e133) derivative_16_17) (congrArg (Expr.smartMul e16) derivative_133_17)).trans (by with_unfolding_all rfl)

theorem derivative_135_17 : e135.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e14) derivative_134_17) (congrArg (Expr.smartMul e134) derivative_14_17)).trans (by with_unfolding_all rfl)

theorem derivative_136_17 : e136.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_137_17 : e137.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_136_17) (congrArg (Expr.smartMul e136) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_138_17 : e138.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_135_17 derivative_137_17).trans (by with_unfolding_all rfl)

theorem derivative_142_17 : e142.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.sin e138))) derivative_138_17).trans (by with_unfolding_all rfl)

theorem derivative_139_17 : e139.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_140_17 : e140.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e2) derivative_139_17) (congrArg (Expr.smartMul e139) derivative_2_17)).trans (by with_unfolding_all rfl)

theorem derivative_141_17 : e141.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.cos e140)) derivative_140_17).trans (by with_unfolding_all rfl)

theorem derivative_143_17 : e143.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e141) derivative_142_17) (congrArg (Expr.smartMul e142) derivative_141_17)).trans (by with_unfolding_all rfl)

theorem derivative_155_17 : e155.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e143) derivative_143_17) (congrArg (Expr.smartMul e143) derivative_143_17)).trans (by with_unfolding_all rfl)

theorem derivative_156_17 : e156.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_155_17).trans (by with_unfolding_all rfl)

theorem derivative_157_17 : e157.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_156_17).trans (by with_unfolding_all rfl)

theorem derivative_158_17 : e158.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e157)))) derivative_157_17).trans (by with_unfolding_all rfl)

theorem derivative_169_17 : e169.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_158_17) (congrArg (Expr.smartMul e158) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_170_17 : e170.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_143_17) (congrArg (Expr.smartMul e143) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_171_17 : e171.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_170_17).trans (by with_unfolding_all rfl)

theorem derivative_172_17 : e172.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_169_17 derivative_171_17).trans (by with_unfolding_all rfl)

theorem derivative_159_17 : e159.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e148) derivative_158_17) (congrArg (Expr.smartMul e158) derivative_148_17)).trans (by with_unfolding_all rfl)

theorem derivative_160_17 : e160.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_143_17) (congrArg (Expr.smartMul e143) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_161_17 : e161.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_159_17 derivative_160_17).trans (by with_unfolding_all rfl)

theorem derivative_162_17 : e162.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_161_17) (congrArg (Expr.smartMul e161) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_163_17 : e163.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_162_17).trans (by with_unfolding_all rfl)

theorem derivative_164_17 : e164.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_27_17 derivative_163_17).trans (by with_unfolding_all rfl)

theorem derivative_165_17 : e165.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.inv (.mul (.rat 2) (.sqrt e164)))) derivative_164_17).trans (by with_unfolding_all rfl)

theorem derivative_166_17 : e166.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_158_17) (congrArg (Expr.smartMul e158) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_167_17 : e167.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_143_17) (congrArg (Expr.smartMul e143) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_168_17 : e168.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_166_17 derivative_167_17).trans (by with_unfolding_all rfl)

theorem derivative_180_17 : e180.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e168) derivative_172_17) (congrArg (Expr.smartMul e172) derivative_168_17)).trans (by with_unfolding_all rfl)

theorem derivative_181_17 : e181.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e180 e180)))) derivative_180_17).trans (by with_unfolding_all rfl)

theorem derivative_179_17 : e179.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e154) derivative_165_17) (congrArg (Expr.smartMul e165) derivative_154_17)).trans (by with_unfolding_all rfl)

theorem derivative_182_17 : e182.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e179) derivative_181_17) (congrArg (Expr.smartMul e181) derivative_179_17)).trans (by with_unfolding_all rfl)

theorem derivative_187_17 : e187.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e182) derivative_186_17) (congrArg (Expr.smartMul e186) derivative_182_17)).trans (by with_unfolding_all rfl)

theorem derivative_177_17 : e177.diff ⟨17, by decide⟩ = e191 := (congrArg (Expr.smartMul (.neg (.inv (.mul e168 e168)))) derivative_168_17).trans (by with_unfolding_all rfl)

theorem derivative_173_17 : e173.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e161) derivative_158_17) (congrArg (Expr.smartMul e158) derivative_161_17)).trans (by with_unfolding_all rfl)

theorem derivative_174_17 : e174.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e165) derivative_143_17) (congrArg (Expr.smartMul e143) derivative_165_17)).trans (by with_unfolding_all rfl)

theorem derivative_175_17 : e175.diff ⟨17, by decide⟩ = e191 := (congrArg Expr.smartNeg derivative_174_17).trans (by with_unfolding_all rfl)

theorem derivative_176_17 : e176.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_173_17 derivative_175_17).trans (by with_unfolding_all rfl)

theorem derivative_178_17 : e178.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e176) derivative_177_17) (congrArg (Expr.smartMul e177) derivative_176_17)).trans (by with_unfolding_all rfl)

theorem derivative_188_17 : e188.diff ⟨17, by decide⟩ = e191 := by with_unfolding_all rfl

theorem derivative_189_17 : e189.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e188) derivative_178_17) (congrArg (Expr.smartMul e178) derivative_188_17)).trans (by with_unfolding_all rfl)

theorem derivative_190_17 : e190.diff ⟨17, by decide⟩ = e191 := (congrArg₂ Expr.smartAdd derivative_187_17 derivative_189_17).trans (by with_unfolding_all rfl)

theorem model_identity : e190 = Risley.PrismChain.axisExpr 3 112 ⟨0, by decide⟩ := by with_unfolding_all rfl

theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr 3 112 ⟨0, by decide⟩) b190 := by
  rw [← model_identity]; exact h190

theorem gradient_identity_0 : e190.diff ⟨0, by decide⟩ = e420 := derivative_190_0

theorem gradient_identity_1 : e190.diff ⟨1, by decide⟩ = e521 := derivative_190_1

theorem gradient_identity_2 : e190.diff ⟨2, by decide⟩ = e568 := derivative_190_2

theorem gradient_identity_3 : e190.diff ⟨3, by decide⟩ = e723 := derivative_190_3

theorem gradient_identity_4 : e190.diff ⟨4, by decide⟩ = e824 := derivative_190_4

theorem gradient_identity_5 : e190.diff ⟨5, by decide⟩ = e871 := derivative_190_5

theorem gradient_identity_6 : e190.diff ⟨6, by decide⟩ = e1026 := derivative_190_6

theorem gradient_identity_7 : e190.diff ⟨7, by decide⟩ = e1127 := derivative_190_7

theorem gradient_identity_8 : e190.diff ⟨8, by decide⟩ = e1174 := derivative_190_8

theorem gradient_identity_9 : e190.diff ⟨9, by decide⟩ = e1318 := derivative_190_9

theorem gradient_identity_10 : e190.diff ⟨10, by decide⟩ = e1408 := derivative_190_10

theorem gradient_identity_11 : e190.diff ⟨11, by decide⟩ = e1444 := derivative_190_11

theorem gradient_identity_12 : e190.diff ⟨12, by decide⟩ = e178 := derivative_190_12

theorem gradient_identity_13 : e190.diff ⟨13, by decide⟩ = e1447 := derivative_190_13

theorem gradient_identity_14 : e190.diff ⟨14, by decide⟩ = e1616 := derivative_190_14

theorem gradient_identity_15 : e190.diff ⟨15, by decide⟩ = e191 := derivative_190_15

theorem gradient_identity_16 : e190.diff ⟨16, by decide⟩ = e1618 := derivative_190_16

theorem gradient_identity_17 : e190.diff ⟨17, by decide⟩ = e191 := derivative_190_17

def gradientBalls : Fin 18 → Ball := ![b420, b521, b568, b723, b824, b871, b1026, b1127, b1174, b1318, b1408, b1444, b178, b1447, b1616, b191, b1618, b191]

theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr 3 112 ⟨0, by decide⟩).diff j) (gradientBalls j) := by
  rw [← model_identity]
  intro j
  fin_cases j
  · rw [gradient_identity_0]; exact h420
  · rw [gradient_identity_1]; exact h521
  · rw [gradient_identity_2]; exact h568
  · rw [gradient_identity_3]; exact h723
  · rw [gradient_identity_4]; exact h824
  · rw [gradient_identity_5]; exact h871
  · rw [gradient_identity_6]; exact h1026
  · rw [gradient_identity_7]; exact h1127
  · rw [gradient_identity_8]; exact h1174
  · rw [gradient_identity_9]; exact h1318
  · rw [gradient_identity_10]; exact h1408
  · rw [gradient_identity_11]; exact h1444
  · rw [gradient_identity_12]; exact h178
  · rw [gradient_identity_13]; exact h1447
  · rw [gradient_identity_14]; exact h1616
  · rw [gradient_identity_15]; exact h191
  · rw [gradient_identity_16]; exact h1618
  · rw [gradient_identity_17]; exact h191

#print axioms optical_enclosure

end Risley.P3NineS112A0Point
