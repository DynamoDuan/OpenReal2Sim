(define (domain openreal2sim)
  (:requirements :strips :negative-preconditions)
  (:types robot object target)
  (:predicates
    ;; 基础状态
    (Holding ?r - robot ?obj - object)
    (GripperClosed ?r - robot)

    ;; 空间关系 - 主方向 (相对观察者/相机视角)
    (InFrontOf ?obj - object ?target - target)
    (Behind ?obj - object ?target - target)
    (LeftOf ?obj - object ?target - target)
    (RightOf ?obj - object ?target - target)

    ;; 空间关系 - 对角线方向
    (FrontLeftOf ?obj - object ?target - target)
    (FrontRightOf ?obj - object ?target - target)
    (BackLeftOf ?obj - object ?target - target)
    (BackRightOf ?obj - object ?target - target)

    ;; 空间关系 - 相对距离
    (Near ?obj - object ?target - target)
    (FarFrom ?obj - object ?target - target)
    (CloserTo ?obj - object ?target - target)

    ;; 空间关系 - 复杂
    (Between ?obj - object ?obj1 - object ?obj2 - object)
    (OnTopOf ?obj - object ?target - target)

    ;; 辅助谓词
    (OnTable ?obj - object)
    (AtPosition ?obj - object ?x - number ?y - number)
  )
)
