# constructor
# self reference
# instance function
def __init__(self, name:str = "default", mobile="123131231"):
    # instance variable
    # self.variable_name
    self.name = name
    self.mobile = mobile
    self.user_id = User.id + 1 
    User.id += 1

def get_user_info(self):
    print(f"user_id: {user_id} user_name: {self.name}")

# class function
@classmethod
def employee_count(cls):
    print(User.id)

@staticmethod
def static_user():
    count = 0
    return "user"




def __init__(self, name, mobile, dept_name):
    self.__super__(self, name, mobile)
    self.dept = Department(dept_name) # composition

def get_user_info(self):  # runtime poly
    print(f"user_id: {user_id} user_name: {self.name} dept_name: {dept_name}")
