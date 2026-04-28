(define (problem video_00210_right_eval)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    table_center - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (RightOf object_00 table_center)
  )
)
