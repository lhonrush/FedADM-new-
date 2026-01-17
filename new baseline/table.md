## baseline表格



| Method       | MNIST-F           | MNIST-O          | CIFAR-10         |
| ------------ | ----------------- | ---------------- | ---------------- |
| FedAvg       | 91.33 ± 0.28      | 86.48 ± 0.42     | 67.61 ± 0.49     |
| FedProx      | 92.67 ± 0.51      | 87.09 ± 0.23     | 69.44 ± 0.31     |
| FedCDA       | 93.31 ± 0.30      | 87.03 ±  0.31    | 70.71 ± 0.63     |
| FedDisco     | 92.93 ± 0.53      | 87.26 ± 0.28     | 71.20 ± 0.57     |
| SCAFFOLD     | 92.36 ± 0.32      | 87.11 ± 0.20     | 70.09 ± 0.54     |
| FedDYN       | 91.87 ± 0.19      | 86.83 ± 0.25     | 68.54 ± 0.40     |
| FedNOVA      | 92.78 ± 0.67      | 87.13 ± 0.22     | 69.21 ± 0.73     |
| MOON         | 91.83 ± 0.55      | 86.87 ± 0.36     | 67.93 ± 0.29     |
| FedDC        | 92.01 ± 0.41      | 86.91 ± 0.41     | 68.86 ± 0.62     |
| FedADM(ours) | **94.29 ±  0.43** | **87.53 ± 0.18** | **72.08 ± 0.38** |

注：每个方法的每个数据进行5次实验，均值±标准差方式计量，5 clients, simple CNN









\documentclass{article}
\usepackage{booktabs}
\usepackage{graphicx}

\begin{document}

\begin{table}[h]
\centering
\caption{Comparison of methods on various datasets}
\begin{tabular}{lccc}
\toprule
\textbf{Method} & \textbf{MNIST-F}         & \textbf{MNIST-O}        & \textbf{CIFAR-10}       \\
\midrule
FedAvg       & 91.33 ± 0.28      & 86.48 ± 0.42     & 67.61 ± 0.49     \\
FedProx      & 92.67 ± 0.51      & 87.09 ± 0.23     & 69.44 ± 0.31     \\
FedCDA       & 93.31 ± 0.30      & 87.03 ± 0.31     & 70.71 ± 0.63     \\
FedDisco     & 92.93 ± 0.53      & 87.26 ± 0.28     & 71.20 ± 0.57     \\
SCAFFOLD     & 92.36 ± 0.32      & 87.11 ± 0.20     & 70.09 ± 0.54     \\
FedDYN       & 91.87 ± 0.19      & 86.83 ± 0.25     & 68.54 ± 0.40     \\
FedNOVA      & 92.78 ± 0.67      & 87.13 ± 0.22     & 69.21 ± 0.73     \\
MOON         & 91.83 ± 0.55      & 86.87 ± 0.36     & 67.93 ± 0.29     \\
FedDC        & 92.01 ± 0.41      & 86.91 ± 0.41     & 68.86 ± 0.62     \\
\textbf{FedADM (ours)} & \textbf{94.29 ± 0.43} & \textbf{87.53 ± 0.18} & \textbf{72.08 ± 0.38} \\
\bottomrule
\end{tabular}
\end{table}

\end{document}