(define (problem pick_and_place_between)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    object_01 - object
    object_02 - object
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (Between object_00 object_01 object_02)
  )
)
