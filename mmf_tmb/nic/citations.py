"""Bibliographic metadata for every nature-inspired optimiser and variant in `mmf_tmb.nic`."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Citation:
    key: str
    algorithm: str
    authors: str
    year: int
    title: str
    venue: str
    doi: str


_MIRJALILI_2014_GWO = Citation(
    key="gwo",
    algorithm="Grey Wolf Optimizer (GWO)",
    authors="Mirjalili, S., Mirjalili, S. M. & Lewis, A.",
    year=2014,
    title="Grey Wolf Optimizer",
    venue="Advances in Engineering Software 69, 46-61",
    doi="10.1016/j.advengsoft.2013.12.007",
)

_EMARY_2016_BGWO = Citation(
    key="bgwo2",
    algorithm="Binary Grey Wolf Optimization (bGWO1 / bGWO2)",
    authors="Emary, E., Zawbaa, H. M. & Grosan, C.",
    year=2016,
    title="Binary grey wolf optimization approaches for feature selection",
    venue="Neurocomputing 172, 371-381",
    doi="10.1016/j.neucom.2015.06.083",
)

_HU_2020_IBGWO = Citation(
    key="bgwo2",
    algorithm="Improved Binary Grey Wolf Optimizer",
    authors="Hu, P., Pan, J.-S. & Chu, S.-C.",
    year=2020,
    title="Improved binary grey wolf optimizer and its application for feature selection",
    venue="Knowledge-Based Systems 195, 105746",
    doi="10.1016/j.knosys.2020.105746",
)

_MOHAMED_2020_GSK = Citation(
    key="gsk",
    algorithm="Gaining-Sharing Knowledge-based Algorithm (GSK)",
    authors="Mohamed, A. W., Hadi, A. A. & Mohamed, A. K.",
    year=2020,
    title="Gaining-sharing knowledge based algorithm for solving optimization problems: a novel nature-inspired algorithm",
    venue="International Journal of Machine Learning and Cybernetics 11, 1501-1529",
    doi="10.1007/s13042-019-01053-x",
)

_MOHAMED_2020_AGSK = Citation(
    key="agsk",
    algorithm="Adaptive Gaining-Sharing Knowledge-based Algorithm (AGSK)",
    authors="Mohamed, A. W., Hadi, A. A., Mohamed, A. K. & Awad, N. H.",
    year=2020,
    title="Evaluating the performance of adaptive gainingSharing knowledge based algorithm on CEC 2020 benchmark problems",
    venue="2020 IEEE Congress on Evolutionary Computation (CEC), 1-8",
    doi="10.1109/CEC48606.2020.9185901",
)

_AGRAWAL_2021_BGSK = Citation(
    key="agsk",
    algorithm="Binary Gaining-Sharing Knowledge-based Algorithm (NBGSK)",
    authors="Agrawal, P., Ganesh, T. & Mohamed, A. W.",
    year=2021,
    title="A novel binary gaining-sharing knowledge-based optimization algorithm for feature selection",
    venue="Neural Computing and Applications 33, 5989-6008",
    doi="10.1007/s00521-020-05375-8",
)

_STUTZLE_2000_MMAS = Citation(
    key="aco",
    algorithm="MAX-MIN Ant System (MMAS-ACO)",
    authors="Stutzle, T. & Hoos, H. H.",
    year=2000,
    title="MAX-MIN Ant System",
    venue="Future Generation Computer Systems 16(8), 889-914",
    doi="10.1016/S0167-739X(00)00043-1",
)

_HOLLAND_1992_GA = Citation(
    key="ga",
    algorithm="Genetic Algorithm (GA)",
    authors="Holland, J. H.",
    year=1992,
    title="Adaptation in Natural and Artificial Systems",
    venue="MIT Press, Cambridge, MA",
    doi="10.7551/mitpress/1090.001.0001",
)

_ROY_2025_AGA = Citation(
    key="aga",
    algorithm="Adaptive Genetic Algorithm (AGA)",
    authors="Roy, A., Saha, P., Gautam, N., Schwenker, F. & Sarkar, R.",
    year=2025,
    title="Adaptive genetic algorithm based deep feature selector for cancer detection in lung histopathological images",
    venue="Scientific Reports 15, 4803",
    doi="10.1038/s41598-025-86362-8",
)

_DO_2022_MGMT_GA = Citation(
    key="aga",
    algorithm="Two-stage Elitist GA Wrapper",
    authors="Do, D. T., Yang, M.-R., Lam, L. H. T., Le, N. Q. K. & Wu, Y.-W.",
    year=2022,
    title="Improving MGMT methylation status prediction of glioblastoma through optimizing radiomics features using genetic algorithm-based machine learning approach",
    venue="Scientific Reports 12, 13412",
    doi="10.1038/s41598-022-17707-w",
)

_ALMUGREN_2019_SURVEY = Citation(
    key="hybrid_survey",
    algorithm="Hybrid Filter-Wrapper Feature Selection Survey",
    authors="Almugren, N. & Alshamlan, H.",
    year=2019,
    title="A survey on hybrid feature selection methods in microarray gene expression data for cancer classification",
    venue="IEEE Access 7, 78533-78548",
    doi="10.1109/ACCESS.2019.2922987",
)

_MIRJALILI_2016_WOA = Citation(
    key="woa",
    algorithm="Whale Optimization Algorithm (WOA)",
    authors="Mirjalili, S. & Lewis, A.",
    year=2016,
    title="The Whale Optimization Algorithm",
    venue="Advances in Engineering Software 95, 51-67",
    doi="10.1016/j.advengsoft.2016.01.008",
)

_SHARMA_2024_IMOWOA = Citation(
    key="imowoa",
    algorithm="Improved Multi-Objective Whale Optimization Algorithm (IMOWOA)",
    authors="Sharma, R., Sharma, K. & Bala, M.",
    year=2024,
    title="Efficient feature selection for histopathological image classification with improved multi-objective WOA",
    venue="Scientific Reports 14, 25163",
    doi="10.1038/s41598-024-75842-y",
)

_BIDGOLI_2023_EMOFS = Citation(
    key="emofs",
    algorithm="Two-Stage Evolutionary Multi-Objective Feature Selection with Frequent Features Histogram (EMOFS-FFH)",
    authors="Asilian Bidgoli, A., Rahnamayan, S., Dehkharghanian, T., Riasatian, A. & Tizhoosh, H. R.",
    year=2023,
    title="Evolutionary computation in action: feature selection for deep embedding spaces of gigapixel pathology images",
    venue="IEEE Transactions on Evolutionary Computation 27(1), 52-66",
    doi="10.1109/TEVC.2022.3178299",
)

_DEB_2014_NSGA3 = Citation(
    key="emofs",
    algorithm="NSGA-III Reference-Point Non-Dominated Sorting",
    authors="Deb, K. & Jain, H.",
    year=2014,
    title="An evolutionary many-objective optimization algorithm using reference-point-based nondominated sorting approach, part I: solving problems with box constraints",
    venue="IEEE Transactions on Evolutionary Computation 18(4), 577-601",
    doi="10.1109/TEVC.2013.2281535",
)

_KENNEDY_1995_PSO = Citation(
    key="pso",
    algorithm="Particle Swarm Optimization (PSO)",
    authors="Kennedy, J. & Eberhart, R.",
    year=1995,
    title="Particle swarm optimization",
    venue="Proceedings of ICNN'95 - International Conference on Neural Networks 4, 1942-1948",
    doi="10.1109/ICNN.1995.488968",
)

_SHI_1998_PSO = Citation(
    key="pso",
    algorithm="Inertia-Weighted PSO",
    authors="Shi, Y. & Eberhart, R.",
    year=1998,
    title="A modified particle swarm optimizer",
    venue="1998 IEEE International Conference on Evolutionary Computation Proceedings, 69-73",
    doi="10.1109/ICEC.1998.699146",
)

_BERGSTRA_2012_RANDOM = Citation(
    key="random",
    algorithm="Random Search Control",
    authors="Bergstra, J. & Bengio, Y.",
    year=2012,
    title="Random search for hyper-parameter optimization",
    venue="Journal of Machine Learning Research 13(10), 281-305",
    doi="10.5555/2188385.2188395",
)

_OSKOUEI_2025_OKEN = Citation(
    key="oken",
    algorithm="OKEN Supervised Evolutionary Dimensionality Reduction",
    authors="Oskouei, S., Asilian Bidgoli, A., Safarpoor, M., Rahnamayan, S. & Tizhoosh, H. R.",
    year=2025,
    title="OKEN: A supervised evolutionary optimizable dimensionality reduction framework for whole slide image classification",
    venue="Bioengineering 12(7), 733",
    doi="10.3390/bioengineering12070733",
)

CITATIONS: dict[str, tuple[Citation, ...]] = {
    "gwo": (_MIRJALILI_2014_GWO, _EMARY_2016_BGWO),
    "bgwo2": (_EMARY_2016_BGWO, _HU_2020_IBGWO, _MIRJALILI_2014_GWO),
    "gsk": (_MOHAMED_2020_GSK,),
    "agsk": (_MOHAMED_2020_AGSK, _AGRAWAL_2021_BGSK, _MOHAMED_2020_GSK),
    "aco": (_STUTZLE_2000_MMAS,),
    "ga": (_HOLLAND_1992_GA,),
    "aga": (_ROY_2025_AGA, _DO_2022_MGMT_GA, _ALMUGREN_2019_SURVEY),
    "woa": (_MIRJALILI_2016_WOA,),
    "imowoa": (_SHARMA_2024_IMOWOA, _MIRJALILI_2016_WOA),
    "emofs": (_BIDGOLI_2023_EMOFS, _DEB_2014_NSGA3),
    "pso": (_KENNEDY_1995_PSO, _SHI_1998_PSO),
    "random": (_BERGSTRA_2012_RANDOM,),
}

RELATED_LITERATURE: tuple[Citation, ...] = (
    _ALMUGREN_2019_SURVEY,
    _OSKOUEI_2025_OKEN,
)


def citations_for_keys(*keys: str | None) -> list[dict[str, str | int]]:
    """Return deduplicated JSON-serialisable citation dicts for one or more optimiser keys."""
    seen_dois: set[str] = set()
    out: list[dict[str, str | int]] = []
    for key in keys:
        if not key or key not in CITATIONS:
            continue
        for cite in CITATIONS[key]:
            if cite.doi in seen_dois:
                continue
            seen_dois.add(cite.doi)
            out.append(asdict(cite))
    return out
