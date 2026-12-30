"""Lean replay of the source projection and physical angle bounds."""
import verify_gains

if __name__ == "__main__":
    verify_gains.TARGETS = {
        "Optic.lean": set(),
        "Launch.lean": {"snell_p_bound", "snell_r_bound", "snell_q_bound"},
        "LaunchGuard.lean": {"snell_launch_guard"},
        "LaunchAngles.lean": {"snell_tan_bound", "snell_q_angles", "snell_r_tan_bound"},
    }
    verify_gains.main()
