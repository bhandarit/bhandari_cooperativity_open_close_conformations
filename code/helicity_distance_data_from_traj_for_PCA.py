import gsd.hoomd
import numpy as np
import freud
import math
import matplotlib.pyplot as plt
import seaborn as sns
import csv
from tqdm import tqdm

# ---------------- Helper functions ----------------
def apply_pbc(positions, box):
    Lx, Ly, Lz, xy, xz, yz = box
    box_lengths = np.array([Lx, Ly, Lz])
    return positions - np.floor(positions / box_lengths) * box_lengths

def apply_pbc_distance(r, box):
    Lx, Ly, Lz, xy, xz, yz = box
    box_lengths = np.array([Lx, Ly, Lz])
    r = r - np.round(r / box_lengths) * box_lengths
    return r

# ---------------- Setup chain structure ----------------
sequence = "MGLFDRLGRVVRANLNDLVSKAEDPEKVLEQAVIDMQEDLVQLRQAVARTIAEEKRTEQRLNQDTQEAKKWEDRAKLALTNGEENLAREALARKKSLTDTAAAYQTQLAQQRTMSENLRRNLAALEAKISEAKTKKNMLQARAKAAKANAELQQTLGGLGTSSATSAFERMENKVLDMEATSQAAGELAGFGIENQFAQLEASSGVEDELAALKASMAGGALPGTSAATPQLEAAPVDSSVPANNASQDDAVIDQELDDLRRRLNNL"

group_indices_one_chain = []
particle_index = 0

for amino_acid in sequence:
    beads = 3 if amino_acid == 'G' else 4
    group_indices_one_chain.append(list(range(particle_index, particle_index + beads)))
    particle_index += beads

NUM_CHAINS = 64
particles_per_chain = len([i for sublist in group_indices_one_chain for i in sublist])

def get_group_indices_for_chain(chain_idx, group_indices_one_chain, particles_per_chain):
    offset = chain_idx * particles_per_chain
    return [[idx + offset for idx in residue] for residue in group_indices_one_chain]

def compute_center_of_mass_group(residue_range, positions, masses, box, group_indices_chain):
    range_indices = [
        index
        for res in range(residue_range[0], residue_range[1] + 1)
        for index in group_indices_chain[res]
    ]
    fragment_positions = positions[range_indices]
    fragment_masses = masses[range_indices]

    fragment_positions = apply_pbc(fragment_positions, box)

    total_mass = np.sum(fragment_masses)
    weighted_sum = np.sum(fragment_positions * fragment_masses[:, None], axis=0)

    return weighted_sum / total_mass

bias_values = np.linspace(0.75, 1.0, 12)

# ---------------- Main analysis ----------------
def analyze_data(bias):

    if bias in [0.75, 1.0]:
        trajectory_name = f"trajectory_bias_{bias}.gsd"
    else:
        trajectory_name = f"trajectory_bias_{bias:.16f}.gsd"

    try:
        trajectory = gsd.hoomd.open(
            f"/home/POLY/bhandarit/Desktop/mount_viper/chain_64_IM30/workspace/43ef74dd463bfa6f52acb921ee73e162/{trajectory_name}",
            'r'
        )[10000:20000]
    except FileNotFoundError:
        print(f"Warning: File {trajectory_name} not found. Skipping...")
        return

    all_chains_timeseries = []
    all_chains_timeseries_helix = []

    # ---------------- Dihedral calculation per chain ----------------
    for chain_idx in tqdm(range(NUM_CHAINS), desc=f"Chains bias {bias}"):

        group_indices_chain = get_group_indices_for_chain(
            chain_idx, group_indices_one_chain, particles_per_chain
        )

        table_psi, table_phi = {}, {}

        dihedral_types = trajectory[0].dihedrals.types
        dihedrals_psi = trajectory[0].dihedrals.typeid == dihedral_types.index('psi')
        dihedrals_phi = trajectory[0].dihedrals.typeid == dihedral_types.index('phi')

        for idx, group in enumerate(trajectory[0].dihedrals.group):
            if all(chain_idx * particles_per_chain <= p < (chain_idx + 1) * particles_per_chain for p in group):
                if dihedrals_psi[idx]:
                    table_psi[group[1]] = group
                if dihedrals_phi[idx]:
                    table_phi[group[2]] = group

        mismatched_keys = table_phi.keys() ^ table_psi.keys()
        for key in mismatched_keys:
            table_psi.pop(key, None)
            table_phi.pop(key, None)

        timeseries = {k: np.zeros((len(trajectory), 2)) for k in table_psi}

        def compute_dihedral(array):
            b1 = array[1] - array[0]
            b2 = array[2] - array[1]
            b3 = array[3] - array[2]

            b2 /= np.linalg.norm(b2)

            n1 = np.cross(b1, b2)
            n1 /= np.linalg.norm(n1)

            n2 = np.cross(b2, b3)
            n2 /= np.linalg.norm(n2)

            m1 = np.cross(n1, b2)

            x = np.dot(n1, n2)
            y = np.dot(m1, n2)

            return -np.arctan2(y, x)

        # ---------------- time evolution ----------------
        for time, frame in enumerate(trajectory):

            positions = frame.particles.position
            box = frame.configuration.box

            unwrapped_positions = freud.box.Box.from_box(box).unwrap(
                positions, frame.particles.image
            )

            for key in table_psi.keys():
                psi_group = table_psi[key]
                phi_group = table_phi[key]

                psi_angle = compute_dihedral(unwrapped_positions[psi_group])
                phi_angle = compute_dihedral(unwrapped_positions[phi_group])

                timeseries[key][time] = [phi_angle, psi_angle]

        def is_helical(angles):
            return (
                (angles[:, 0] > math.radians(-160)) &
                (angles[:, 0] < math.radians(-20)) &
                (angles[:, 1] > math.radians(-120)) &
                (angles[:, 1] < math.radians(50))
            )

        timeseries_helix = {}
        keys = list(timeseries.keys())

        for idx, key in enumerate(keys[1:-1]):
            left = keys[idx - 1]
            right = keys[idx + 1]

            helical = (
                is_helical(timeseries[key]) &
                is_helical(timeseries[left]) &
                is_helical(timeseries[right])
            )

            timeseries_helix[idx + 2] = helical

        all_chains_timeseries.append(timeseries)
        all_chains_timeseries_helix.append(timeseries_helix)

    # ---------------- residue fragments ----------------
    residue_ranges = [
        (2, 22), (26, 80), (84, 136),
        (137, 156), (164, 190),
        (192, 215), (251, 264)
    ]

    # store ALL chains
    chain_fragment_propensities = {
        idx: np.zeros((NUM_CHAINS, len(trajectory)))
        for idx in range(len(residue_ranges))
    }

    # ---------------- HELIX PROPENSITY (NO AVERAGING) ----------------
    for chain_idx in range(NUM_CHAINS):
        timeseries_helix = all_chains_timeseries_helix[chain_idx]

        for frag_idx, residue_range in enumerate(residue_ranges):

            fragment_keys = [
                key for key in range(residue_range[0], residue_range[1] + 1)
                if key in timeseries_helix
            ]

            if fragment_keys:
                prop = np.array([
                    np.mean([
                        timeseries_helix[key][time]
                        for key in fragment_keys
                    ])
                    for time in range(len(trajectory))
                ])

                chain_fragment_propensities[frag_idx][chain_idx] = prop

    # ---------------- SAVE HELIX (ALL CHAINS) ----------------
    for frag_idx in chain_fragment_propensities:

        with open(
            f'fragment_{frag_idx}_propensity_bias_{bias:.2f}_all_chains.csv',
            'w',
            newline=''
        ) as file:

            writer = csv.writer(file)

            header = ["Time Frame"] + [f"Chain_{c}" for c in range(NUM_CHAINS)]
            writer.writerow(header)

            for time in range(len(trajectory)):
                row = [time]
                for chain_idx in range(NUM_CHAINS):
                    row.append(chain_fragment_propensities[frag_idx][chain_idx][time])
                writer.writerow(row)

    # ---------------- DISTANCES (ALL CHAINS) ----------------
    chain_fragment_distances = {
        (i, j): np.zeros((NUM_CHAINS, len(trajectory)))
        for i in range(len(residue_ranges))
        for j in range(len(residue_ranges)) if i < j
    }

    for i, range_i in enumerate(residue_ranges):
        for j, range_j in enumerate(residue_ranges):

            if i < j:

                for chain_idx in range(NUM_CHAINS):

                    group_indices_chain = get_group_indices_for_chain(
                        chain_idx, group_indices_one_chain, particles_per_chain
                    )

                    distances = []

                    for frame in trajectory:
                        positions = frame.particles.position
                        masses = frame.particles.mass
                        box = frame.configuration.box

                        com_i = compute_center_of_mass_group(
                            range_i, positions, masses, box, group_indices_chain
                        )
                        com_j = compute_center_of_mass_group(
                            range_j, positions, masses, box, group_indices_chain
                        )

                        dvec = apply_pbc_distance(com_j - com_i, box)
                        distances.append(np.linalg.norm(dvec))

                    chain_fragment_distances[(i, j)][chain_idx] = np.array(distances)

                # ---------------- SAVE ALL CHAINS ----------------
                with open(
                    f'fragment_{i}_{j}_distances_bias_{bias:.2f}_all_chains.csv',
                    'w',
                    newline=''
                ) as file:

                    writer = csv.writer(file)

                    header = ["Time Frame"] + [f"Chain_{c}" for c in range(NUM_CHAINS)]
                    writer.writerow(header)

                    for time in range(len(trajectory)):
                        row = [time]
                        for chain_idx in range(NUM_CHAINS):
                            row.append(chain_fragment_distances[(i, j)][chain_idx][time])
                        writer.writerow(row)

# ---------------- Run ----------------
for bias in bias_values:
    analyze_data(bias)
