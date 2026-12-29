# Zero-extent and rank guard reconciliation

Original #9 introduced the 32-axis bound and empty matmul return after all descriptor and alias checks. Both guards and huge-axis guest cases now exist in the borrowed TensorOps implementation on reconciled P0 068ec808e5967eaf00f1d123bb314c0d1341a3f5. Retain that implementation, do not reintroduce obsolete unqualified signatures. The remaining gate is exact compiler guest execution; no guest success implied.
