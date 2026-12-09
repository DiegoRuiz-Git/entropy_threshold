import stim
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.optimize import brentq

def H2(p):
    if p <= 0 or p>=1:
        return 0
    return - p * np.log2(p) - (1-p) * np.log2(1-p)


# Period-4 schedule of the Bacon-Shor checks (arXiv:2504.02749, Fig. 1 and 2)
# Qubit (r,c) is on row r (from the top) and column c (from the left) of a d x d lattice
# XX check (r,c) acts on qubits (r,c) and (r,c+1), ZZ check (r,c) acts on qubits (r,c) and (r+1,c)

def XX_measured(step,r,c):
    if step%4 == 0:
        column_full = c%4 in [0,3]
    else:
        column_full = c%4 in [1,2]
    single_row = 3 if c%4 in [0,1] else 1
    return column_full or r%4 == single_row


def ZZ_measured(step,r,c):
    if step%4 == 1:
        row_full = r%4 in [0,3]
    else:
        row_full = r%4 in [1,2]
    single_column = 1 if r%4 in [0,1] else 3
    return row_full or c%4 == single_column


# Memory X circuit with the X-type detectors, d = 4n+1
def CreateCircuit_X(d,periods):

    circuit = stim.Circuit()

    measurement = {}        # (step,r,c) -> index of the XX measurement
    nb_measurements = 0
    nb_detectors = 0
    bulk_detector = -1

    # data prep
    circuit.append('RX',range(d*d))
    circuit.append('TICK')

    for step in range(4*periods):

        # XX checks (even columns, then odd columns)
        if step%2 == 0:
            for parity in range(2):
                for c in range(parity,d-1,2):
                    for r in range(d):
                        if XX_measured(step,r,c):
                            circuit.append('MXX',[r*d+c,r*d+c+1])
                            measurement[step,r,c] = nb_measurements
                            nb_measurements += 1
                circuit.append('TICK')

        # ZZ checks (even rows, then odd rows)
        if step%2 == 1:
            for parity in range(2):
                for r in range(parity,d-1,2):
                    for c in range(d):
                        if ZZ_measured(step,r,c):
                            circuit.append('MZZ',[r*d+c,(r+1)*d+c])
                            nb_measurements += 1
                circuit.append('TICK')

        # detectors: products of XX checks of the same column over three XX steps
        if step%2 == 0 and step>=4:
            for c in range(d-1):

                # column fully measured at this step
                if XX_measured(step,0,c) and XX_measured(step,2,c):

                    single_row = 3 if c%4 in [0,1] else 1

                    # the column is cut into segments after the rows r = 3 - c%4 (mod 4)
                    segments = []
                    segment = []
                    for r in range(d):
                        segment.append(r)
                        if r%4 == 3 - c%4 or r == d-1:
                            segments.append(segment)
                            segment = []

                    for segment in segments:
                        # single checks measured at the previous XX step, at both ends of the segment
                        singles = set([r for r in [segment[0]-1,segment[0],segment[-1],segment[-1]+1]
                                       if r>=0 and r<d and r%4 == single_row])
                        # segment known after the full measurement of the column, one period before
                        previous = set(segment) ^ singles

                        records = ([measurement[step,r,c] for r in segment]
                                   + [measurement[step-2,r,c] for r in singles]
                                   + [measurement[step-4,r,c] for r in previous])
                        circuit.append("DETECTOR",[stim.target_rec(i-nb_measurements) for i in records])

                        # detector in the bulk of the circuit
                        if c == 4*(d//8) and segment[0] == 4*(d//8) and step == 4*(periods//2):
                            bulk_detector = nb_detectors
                        nb_detectors += 1

    return circuit,bulk_detector


# Uniform noise model of arXiv:2504.02749
def AddNoise(circuit,p):

    result = stim.Circuit()

    qubit_processed = []

    for instruction_index,instruction in enumerate(circuit):

        if instruction.name == 'RX':
            result.append(instruction)
            result.append("Z_ERROR",[target.qubit_value for target in instruction.targets_copy()],p)
            qubit_processed += [target.qubit_value for target in instruction.targets_copy()]

        elif instruction.name in ['MXX','MZZ']:
            result.append(instruction.name,[target.qubit_value for target in instruction.targets_copy()],p)
            result.append("DEPOLARIZE2",[target.qubit_value for target in instruction.targets_copy()],p)
            qubit_processed += [target.qubit_value for target in instruction.targets_copy()]

        elif instruction.name == 'TICK':
            for i in range(circuit.num_qubits):
                if i not in qubit_processed:
                    result.append("DEPOLARIZE1",i,p)
            result.append(instruction)
            qubit_processed = []

        else:
            result.append(instruction)

    circuit = result

    return circuit

# H(E) for circuit-level

d = 13
periods = 6
p = 1e-3
circuit,bulk_detector = CreateCircuit_X(d, periods)
circuit = AddNoise(circuit, p)
dem = circuit.detector_error_model()

errors = []
nb_stab_shared = []

for instruction in dem:
    num_detectors = 0
    error_part_stab = False
    for detector in instruction.targets_copy():
        if str(detector)[0] == 'D':
            # detector in the bulk of the circuit
            if detector.val == bulk_detector:
                error_part_stab = True
                num_detectors+=1
            else:
                num_detectors+=1
    if error_part_stab:
        errors.append(instruction.args_copy()[0])
        nb_stab_shared.append(num_detectors)


def H_E_circuit(p):
    H_tot = 0
    for index,error in enumerate(errors):
        H_tot += 1/nb_stab_shared[index]*H2(error*p/1e-3)

    return H_tot

# H(S) for circuit-level

syndrome_errors = []

for instruction in dem:
    for detector in instruction.targets_copy():
        if str(detector)[0] == 'D':
            if detector.val == bulk_detector:
                syndrome_errors.append(instruction.args_copy()[0])

syndrome_errors = np.array(syndrome_errors)

def H_stab_circuit(p):
    return H2(0.5 * (1 - np.prod(1 - 2 * syndrome_errors*p/1e-3)))

# entropy threshold

p_entropy = brentq(lambda p: H_E_circuit(p) - H_stab_circuit(p), 1e-4, 1e-1)
print(f'entropy threshold: {100*p_entropy:.2f}%')


matplotlib.use('Agg')
plt.style.use('rgplot')

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

plt.figure(figsize = (3,2))

p_list = np.logspace(-3,-2,100)

plt.plot(p_list,[H_stab_circuit(p) for p in p_list],  label = r'$H(S)$', c=colors[0])
plt.plot(p_list,[H_E_circuit(p) for p in p_list], label = r'$H(E)$', c=colors[1])
# threshold of arXiv:2504.02749 (minimum-weight perfect matching)
plt.plot([0.003,0.003], [0.3,0.8], '-', c='k')


plt.loglog()
plt.ylabel('entropy', fontsize = 7)
plt.xlabel(r'$p$', fontsize = 9)
textes_legende = plt.legend().get_texts()
textes_legende[0].set_fontsize(9)
textes_legende[1].set_fontsize(9)

plt.xticks(fontsize = 7)
plt.yticks(fontsize = 7)
plt.tick_params(axis='both', which='minor', label1On=False, label2On=False)
plt.xlim((1e-3,1e-2))
plt.ylim((1e-1,2))
plt.plot()
