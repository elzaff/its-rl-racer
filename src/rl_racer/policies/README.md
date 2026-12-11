# Policy per agent (untuk balapan)

Taruh `policy.npz` hasil training tiap orang di sini, ganti namanya jadi nama agent:

    policies/umar.npz
    policies/budi.npz

Lalu `colcon build` lagi, dan jalankan:

    ros2 launch rl_racer race.launch.py agents:=umar,budi laps:=3

Nama agent = nama file tanpa `.npz` (huruf kecil, tanpa spasi). Maksimal 4 agent.
