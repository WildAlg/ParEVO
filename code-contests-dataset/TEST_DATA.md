# DMOJ test data

We do not redistribute the test data. For 25 of the 28 problems we use, the contest organisers publish it, and the official files are identical to the DMOJ test files we used (checked by checksum in December 2026). For the other 3 problems the test data is not public.

## Where to get it

| DMOJ problem | Used in | Official test data (task folder) |
|---|---|---|
| [ccc15s1](https://dmoj.ca/problem/ccc15s1) | Table 3 | https://cemc.uwaterloo.ca/sites/default/files/documents/2015/2015CCCSeniorTestData.zip (S1) |
| [ccc16j3](https://dmoj.ca/problem/ccc16j3) | Table 8 | https://cemc.uwaterloo.ca/sites/default/files/documents/2016/2016CCCJuniorTestData.zip (J3) |
| [ccc24s4](https://dmoj.ca/problem/ccc24s4) | Table 3 | **Not published** (CEMC releases only the 2024 Junior data) |
| [cco08p2](https://dmoj.ca/problem/cco08p2) | Table 3 | **Not published** (no CCO 2008 data on CEMC) |
| [cco08p4](https://dmoj.ca/problem/cco08p4) | Table 9 | **Not published** (no CCO 2008 data on CEMC) |
| [cco16p1](https://dmoj.ca/problem/cco16p1) | Table 3 | https://cemc.uwaterloo.ca/sites/default/files/documents/2016/2016CCOTestData.zip (field_trip) |
| [coci06c1p5](https://dmoj.ca/problem/coci06c1p5) | Table 8 | https://hsin.hr/coci/archive/2006_2007/contest1_testdata.zip (bond) |
| [coci08c6p5](https://dmoj.ca/problem/coci08c6p5) | Table 3 | https://hsin.hr/coci/archive/2008_2009/contest6_testdata.zip (dostava) |
| [coci11c1p3](https://dmoj.ca/problem/coci11c1p3) | Tables 8, 9 | https://hsin.hr/coci/archive/2011_2012/contest1_testdata.zip (x3) |
| [coci12c1p4](https://dmoj.ca/problem/coci12c1p4) | Table 8 | https://hsin.hr/coci/archive/2012_2013/contest1_testdata.zip (ljubomora) |
| [coci13c2p5](https://dmoj.ca/problem/coci13c2p5) | Table 3 | https://hsin.hr/coci/archive/2013_2014/contest2_testdata.zip (paleta) |
| [coci14c2p5](https://dmoj.ca/problem/coci14c2p5) | Table 3 | https://hsin.hr/coci/archive/2014_2015/contest2_testdata.zip (suma) |
| [coci17c4p1](https://dmoj.ca/problem/coci17c4p1) | Table 8 | https://hsin.hr/coci/archive/2017_2018/contest4_testdata.zip (rasvjeta) |
| [coci18c1p5](https://dmoj.ca/problem/coci18c1p5) | Table 3 | https://hsin.hr/coci/archive/2018_2019/contest1_testdata.zip (teoreticar) |
| [coci19c1p3](https://dmoj.ca/problem/coci19c1p3) | Tables 3, 9 | https://hsin.hr/coci/archive/2019_2020/contest1_testdata.zip (dzumbus) |
| [coci21c3p2](https://dmoj.ca/problem/coci21c3p2) | Table 3 | https://hsin.hr/coci/archive/2021_2022/contest3_testdata.zip (cijanobakterije) |
| [coci21c5p3](https://dmoj.ca/problem/coci21c5p3) | Table 3 | https://hsin.hr/coci/archive/2021_2022/contest5_testdata.zip (fliper) |
| [coci22c1p3](https://dmoj.ca/problem/coci22c1p3) | Table 3 | https://hsin.hr/coci/archive/2022_2023/contest1_testdata.zip (berilij) |
| [coci22c3p1](https://dmoj.ca/problem/coci22c3p1) | Table 8 | https://hsin.hr/coci/archive/2022_2023/contest3_testdata.zip (estimathon) |
| [coci22c3p3](https://dmoj.ca/problem/coci22c3p3) | Table 3 | https://hsin.hr/coci/archive/2022_2023/contest3_testdata.zip (baltazar) |
| [coci23c2p2](https://dmoj.ca/problem/coci23c2p2) | Tables 3, 9 | https://hsin.hr/coci/archive/2023_2024/contest2_testdata.zip (pingvin) |
| [coci23c4p5](https://dmoj.ca/problem/coci23c4p5) | Table 3 | https://hsin.hr/coci/archive/2023_2024/contest4_testdata.zip (roboti) |
| [coi06p2](https://dmoj.ca/problem/coi06p2) | Table 3 | https://hsin.hr/coci/archive/2006_2007/olympiad_testdata.zip (policija) |
| [coi16p2](https://dmoj.ca/problem/coi16p2) | Table 3 | https://hsin.hr/coci/archive/2016_2017/olympiad_testdata.zip (raspad) |
| [crci08p1](https://dmoj.ca/problem/crci08p1) | Table 8 | https://hsin.hr/coci/archive/2008_2009/regional_testdata.zip (official_test_data/nop) |
| [ioi08p2](https://dmoj.ca/problem/ioi08p2) | Table 3 | https://ioinformatics.org/files/ioi2008tests.zip (islands) |
| [joi13op2](https://dmoj.ca/problem/joi13op2) | Table 3 | https://s3-ap-northeast-1.amazonaws.com/data.cms.ioi-jp.org/open-2013/synchronization.zip |
| [joi20scd4p1](https://dmoj.ca/problem/joi20scd4p1) | Table 3 | https://www2.ioi-jp.org/camp/2020/2020-sp-tasks/day4/capital_city-data.zip |


## How to set it up
The judge (`run_judge.py`) reads DMOJ-format problems from `dmoj_problems/<problem_id>/`. Each problem folder needs the test files and an `init.yml` that lists the test cases, their batches and the checker ([DMOJ problem format](https://docs.dmoj.ca/#/problem_format/problem_format)).

1. Download the package for each problem and copy its task's test files into `dmoj_problems/<problem_id>/`.
2. Write `init.yml` following the batches and scoring on the DMOJ problem page.
   - **Coverage:** include every official test file, including the COCI sample ("dummy") cases.
   - **Checkers:** use a checker that accepts any valid answer where the statement allows several. coci06c1p5 uses floating-point output with a tolerance. coci18c1p5, coci21c5p3 and coi06p2 need the task's own checker; COCI packages ship one.
3. **File names:** the official file names match DMOJ's, with three exceptions:
   - The JOI packages (joi13op2, joi20scd4p1) name the files `NN-NN.txt` in input and output folders.
   - cco16p1 names its sample `sample` rather than `0`.

   For these, the file names in your `init.yml` just need to match the files you copied.

## Larger generated tests (Table 9)
For the Table 9 runs we added generated test cases to some problems. The scripts are in `generators/` and are copied into place by `spread_generators.sh`. Each generator writes its cases with expected outputs and appends them to the problem's `init.yml`.

For coci23c2p2, the generator raises the grid size from the statement's `n ≤ 100` to `n ≤ 200`. The Table 9 statement in `problems.csv` reflects this, while `dmoj_training_problems/coci23c2p2/problem_description.txt` keeps the original limit used in Table 3.

The Table 3 searches used the official test data only.
