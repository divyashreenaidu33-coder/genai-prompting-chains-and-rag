# variable
age = 30 #Integer
first_name = "Divya" # _ is used to separate variable name
above_eighteen_age = True # boolean 
personId = 13.36
print(str(age) + " " + first_name + " " + str(personId)) # + will not support int + str

#receive input from the user
birth_year = input("enter your birth year? ") # input function will be giving back string
# birth year will be returned as string
current_age = 2026 - int(birth_year)
print("Your current age is " + str(current_age))
# Type conversions 
# int(), str(), float(), bool()

course_name = "Agentic AI for developer"
# course name is a string here
# string is an object, it will have few methods which you can utilize internally
print(course_name.replace("AI","ai"))
print(course_name.find("A")) # find the index for A (A and a are different, python is case sensitive)

# see if your string contains a charater or sequence of characters
print('Agentic' in course_name) # It will return a boolean which is true

# Arithmetic operators (a+b, a-b, a*b, a/b (float), a//b(no reminder), a%b, a ** b (a to the power b))
# comparison operators (==, !=, >=, <=, > , <)
a = 5
b = 6
result = b > a
print(result) # print result